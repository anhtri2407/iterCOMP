import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run


class ReaderModelTests(unittest.TestCase):
    def test_reader_override_is_saved_in_results(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data.jsonl'
            output = Path(directory) / 'results.jsonl'
            data.write_text('{}\n', encoding='utf-8')
            args = ['run.py', '--dataset', 'musique', '--data', str(data), '--output', str(output),
                    '--reader-model', 'gemini-3.1-flash-lite']
            with patch.object(run.sys, 'argv', args), patch.object(run, 'load_dotenv'), \
                 patch.dict(os.environ, {'GEMINI_API_KEY': 'test', 'GEMINI_READER_MODEL': 'other-model'}), \
                 patch.object(run, 'load_examples', return_value=[SimpleNamespace(id='1')]), \
                 patch.object(run, 'Gemini') as llm, patch.object(run, 'BGERetriever'), \
                 patch.object(run, 'run_example', return_value={'id': '1'}):
                run.main()
            self.assertEqual(llm.call_args.args[2], 'gemini-3.1-flash-lite')
            self.assertEqual(json.loads(output.read_text())['config']['reader_model'], 'gemini-3.1-flash-lite')


if __name__ == '__main__':
    unittest.main()
