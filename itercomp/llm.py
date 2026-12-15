import json
import random
import time


class Gemini:
    def __init__(self, api_key, controller_model, reader_model, temperature=0, retries=4):
        from google import genai
        from google.genai import types
        if not api_key:
            raise ValueError('Set GEMINI_API_KEY in .env or your environment.')
        self.client = genai.Client(api_key=api_key)
        self.types = types
        self.controller_model = controller_model
        self.reader_model = reader_model
        self.temperature = temperature
        self.retries = retries
        self.usage = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'thought_tokens': 0}

    def generate(self, model, prompt, schema):
        for attempt in range(self.retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=model, contents=prompt,
                    config=self.types.GenerateContentConfig(temperature=self.temperature,
                        response_mime_type='application/json', response_json_schema=schema))
                self.usage['calls'] += 1
                usage = response.usage_metadata
                if usage:
                    self.usage['input_tokens'] += usage.prompt_token_count or 0
                    self.usage['output_tokens'] += usage.candidates_token_count or 0
                    self.usage['thought_tokens'] += usage.thoughts_token_count or 0
                if not response.text:
                    raise ValueError('Gemini returned an empty response')
                return json.loads(response.text)
            except Exception as exc:
                # Retry only quota and transient server/network failures.
                code = getattr(exc, 'code', None)
                transient = code in (429, 500, 502, 503, 504) or isinstance(exc, (TimeoutError, ConnectionError))
                if not transient or attempt == self.retries:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))

    def judge(self, question, context):
        schema = {'type': 'object', 'properties': {'answerable': {'type': 'boolean'},
                  'follow_up_question': {'type': 'string'}}, 'required': ['answerable', 'follow_up_question']}
        prompt = ('Given the Question and Information, determine whether the Information alone is sufficient '
                  'to answer the Question, including by logically combining statements. If insufficient, '
                  'write a specific follow-up question identifying the most essential missing information. '
                  'If sufficient, leave follow_up_question empty. Do not use outside knowledge.\n\n'
                  f'Question: {question}\nInformation:\n{context}')
        result = self.generate(self.controller_model, prompt, schema)
        if not isinstance(result.get('answerable'), bool) or not isinstance(result.get('follow_up_question'), str):
            raise ValueError(f'Invalid controller output: {result}')
        return result

    def answer(self, question, context):
        schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}}, 'required': ['answer']}
        prompt = ('Answer the question using only the information below. Give a short answer without explanation. '
                  'If the information is insufficient, respond with "unanswerable".\n\n'
                  f'Question: {question}\nInformation:\n{context}')
        result = self.generate(self.reader_model, prompt, schema)
        if not isinstance(result.get('answer'), str):
            raise ValueError(f'Invalid reader output: {result}')
        return result['answer'].strip()
