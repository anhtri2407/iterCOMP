# IterCOMP: pipeline thực nghiệm

Pipeline hỏi đáp multi-hop với nén ngữ cảnh theo IterCOMP, dùng Gemini API làm controller và reader, và BGE-M3 để xếp hạng bằng chứng. Tham khảo [paper IterCOMP](https://aclanthology.org/2026.acl-long.1559/).

## Chuẩn bị

Cần `uv`, Python 3.10–3.12 và kết nối mạng để tải BGE-M3 và truy cập Gemini API. BGE-M3 lớn (thư viện có thể tải hơn 4 GB trọng số và tệp liên quan) và chạy trên CPU sẽ chậm. Lockfile mặc định dùng PyTorch CPU; để dùng GPU cần cấu hình nguồn PyTorch CUDA bằng uv và tạo lại lockfile phù hợp, sau đó đặt `BGE_DEVICE=cuda:0` trong `.env`.

```bash
uv sync --locked
uv run python scripts/download_musique.py
```

Trong workspace này môi trường uv và dữ liệu dev MuSiQue đã được chuẩn bị. Dependency được quản lý bằng `pyproject.toml` và `uv.lock`.

Tạo API key tại [Google AI Studio](https://aistudio.google.com/apikey), sau đó điền vào file `.env` đã tạo sẵn:

```dotenv
GEMINI_API_KEY=điền_key_ở_đây
```

File `.env` được git bỏ qua; `.env.example` là mẫu không chứa thông tin bí mật. Controller và reader mặc định dùng `gemini-3.5-flash-lite`; có thể thay bằng model khác qua `GEMINI_CONTROLLER_MODEL` và `GEMINI_READER_MODEL` nếu project được phép sử dụng. Kiểm tra quota và giá trong Google AI Studio trước khi chạy nhiều mẫu. Mỗi mẫu IterCOMP cần tối đa 5 lần gọi controller và 1 lần gọi reader, chưa tính lần thử lại.

Để dùng Gemini 3.5 Flash-Lite làm controller, đặt `GEMINI_CONTROLLER_MODEL=gemini-3.5-flash-lite` trong `.env` hoặc bỏ biến này để dùng giá trị mặc định. Model controller được lưu trong cấu hình JSONL và được kiểm tra khi `--resume`.

Theo cấu hình mặc định, IterCOMP dùng một lượt `gemini-3.5-flash-lite` cho cả quyết định đủ bằng chứng và sinh câu hỏi phụ; reader cũng dùng model này. BridgeCOMP tách controller: gate `gemini-decision-2` quyết định đủ bằng chứng, còn `gemini-3.5-flash-lite` sinh câu hỏi phụ khi cần; reader chính vẫn là `gemini-3.5-flash-lite`. Các phương pháp `raw`, `oracle` và `single` không gọi controller hay gate, chỉ gọi reader. Kiểm tra độ bền reader với 3.1 là lần chạy riêng như bên dưới.

Để kiểm tra độ bền với reader `gemini-3.1-flash-lite`, chạy lại từng phương pháp trên cùng tập mẫu với `--reader-model gemini-3.1-flash-lite` và file output mới, ví dụ:

```bash
uv run python scripts/run.py --dataset musique --data data/musique_ans_v1.0_dev.jsonl --method itercomp --limit 10 --sample --seed 42 --reader-model gemini-3.1-flash-lite --output outputs/musique_itercomp_gemini31.jsonl
```

Tùy chọn `--reader-model` ưu tiên hơn `GEMINI_READER_MODEL`; model được lưu trong cấu hình JSONL và được kiểm tra khi `--resume`. Lặp lại với cùng reader cho từng phương pháp cần so sánh; lệnh trên chỉ chạy IterCOMP và có thể phát sinh phí API.

## Chạy thử

```bash
# Cùng tập 10 câu hỏi, chọn ngẫu nhiên nhưng cố định với seed 42
uv run python scripts/run.py --dataset musique --data data/musique_ans_v1.0_dev.jsonl --method raw --limit 10 --sample --seed 42 --output outputs/musique_raw.jsonl
uv run python scripts/run.py --dataset musique --data data/musique_ans_v1.0_dev.jsonl --method single --limit 10 --sample --seed 42 --output outputs/musique_single.jsonl
uv run python scripts/run.py --dataset musique --data data/musique_ans_v1.0_dev.jsonl --method itercomp --limit 10 --sample --seed 42 --output outputs/musique_itercomp.jsonl
uv run python scripts/run.py --dataset musique --data data/musique_ans_v1.0_dev.jsonl --method bridgecomp --limit 10 --sample --seed 42 --output outputs/musique_bridgecomp.jsonl
uv run python scripts/run.py --dataset musique --data data/musique_ans_v1.0_dev.jsonl --method oracle --limit 10 --sample --seed 42 --output outputs/musique_oracle.jsonl
uv run python scripts/evaluate.py outputs/musique_raw.jsonl outputs/musique_single.jsonl outputs/musique_itercomp.jsonl outputs/musique_oracle.jsonl
```

Các phương pháp: `raw` dùng tất cả tài liệu; `oracle` dùng toàn bộ tài liệu được gắn nhãn hỗ trợ; `single` chỉ lọc theo câu hỏi gốc một lượt; `itercomp` lọc lặp và tích lũy bằng chứng. `single` là đối chứng tự xây dựng, **không phải** RECOMP. LLMLingua, LongLLMLingua, R2C và các baseline khác trong paper chưa được tích hợp.

### BridgeCOMP

`bridgecomp` là đề xuất thực nghiệm dựa trên slide, chưa có kết quả chất lượng hoặc tiết kiệm chi phí được xác nhận. Cần Python 3.11–3.12, `google-genai` 3.2+ và quyền truy cập Gemini Decisions API ([hướng dẫn Google](https://codelabs.developers.google.com/getting-started-with-gemini-decisions-api)). Các phương pháp khác vẫn hỗ trợ Python 3.10.

* BGE-M3 mã hóa từng câu có tiền tố `[title] ` khi có title, nếu không có thì dùng câu gốc. Context cho gate và reader vẫn nhóm câu theo tài liệu và in title một lần, như các phương pháp khác; số token nén phản ánh context thực tế này.
* Vòng đầu dùng cùng percentile và điểm kép như IterCOMP. Từ vòng hai, tính trung bình và độ lệch chuẩn quần thể của điểm kép trên các câu chưa chọn; chọn điểm >= μ + α σ, kẹp số lượng 2–5 (hoặc toàn bộ nếu còn ít hơn 2). Nếu không đủ 2 câu trên ngưỡng, bổ sung theo điểm giảm dần; điểm bằng nhau ưu tiên thứ tự gốc. Bằng chứng được tích lũy. `--bridge-alpha` mặc định 1.0 là lựa chọn triển khai có thể điều chỉnh.
* Gate `gemini-decision-2` nhận câu hỏi gốc và context tích lũy, chấm xác suất đủ bằng chứng không dùng kiến thức ngoài. Dừng khi xác suất >= `--gate-threshold` (mặc định 0.5, cần hiệu chỉnh thực nghiệm); nếu chưa đủ và còn vòng cùng câu chưa chọn, controller sinh câu hỏi phụ. Vòng cuối không sinh câu hỏi phụ. Đặt `GEMINI_GATE_MODEL` để đổi model Decisions API. Model, ngưỡng và α được lưu trong cấu hình JSONL để kiểm tra khi resume; trace ghi xác suất, ngưỡng động và lý do dừng.
* Usage tổng gồm gate, controller và reader khi API trả metadata; chưa tách chi phí từng model. Tối đa 5 gate, 4 controller và 1 reader cho 5 vòng, chưa tính retry. Không suy ra giá thực tế từ các con số minh họa trong slide.

Kết quả được ghi từng mẫu vào JSONL. Nếu chạy gián đoạn, chạy lại cùng lệnh với `--resume` để bỏ qua các mẫu hoàn thành. Để mở rộng tập mẫu, tăng `--limit` với cùng `--sample` và `--seed`; không thay đổi cấu hình của file kết quả. Dùng file output mới khi thay model, dataset hoặc tham số. Không chạy hai tiến trình ghi cùng một file. Để chạy toàn bộ dev, bỏ `--limit` sau khi kiểm tra quota.

## Tham số và đầu ra

`--weight` mặc định 0.6, `--max-iterations` mặc định 5. Ngưỡng percentile mặc định 90 cho MuSiQue/HotpotQA và 85 cho 2Wiki, theo paper; thay bằng `--percentile`. Kết quả gồm câu trả lời, gold answers, EM/F1, các câu được chọn, câu hỏi phụ và phán đoán theo từng vòng, thời gian, số lần gọi API và token usage Gemini trả về.

`scripts/evaluate.py` báo EM/F1 dưới dạng phần trăm, tỷ lệ tổng token ngữ cảnh nén/tổng token gốc, trung bình tỷ lệ từng mẫu, thời gian, số vòng và tổng usage. Token nén được đếm bằng tokenizer BGE-M3 như một **ước lượng nhất quán**, không phải số token Gemini tính phí. API usage bao gồm controller và reader của các request thành công có metadata; retry lỗi có thể không được thống kê. Thời gian là end-to-end cho từng mẫu, không bao gồm tải model, và chưa suy ra chi phí tiền thực tế.

MuSiQue: dữ liệu là JSONL chính thức `musique_ans_v1.0_dev`; script tải một bản mirror có kiểm tra SHA-256. Ngoài ra hỗ trợ file JSON gốc HotpotQA distractor dev và 2WikiMultiHopQA có các trường `context`, `supporting_facts`, `question`, `answer`, `_id`; cung cấp qua `--dataset hotpotqa` hoặc `--dataset 2wiki` và `--data <path>`. Dùng cùng tập câu hỏi và cùng reader khi so sánh. Oracle chọn theo **tài liệu hỗ trợ**, không chỉ riêng câu hỗ trợ.

### VIMQA (Parquet)

Tải [nguyenlab/vimqa](https://huggingface.co/datasets/nguyenlab/vimqa) về thư mục `data/vimqa/` (`data/` được Git bỏ qua, không commit dataset). Có thể đọc trực tiếp split Parquet, không cần chuyển sang JSON:

```bash
uv run python scripts/run.py --dataset vimqa --data data/vimqa/data/validation-00000-of-00001.parquet --method raw --limit 10 --sample --seed 42 --output outputs/vimqa_raw.jsonl
```

Lệnh này gọi Gemini và có thể phát sinh phí. Thư mục `data` là cấu hình distractor; `gold_only` chỉ gồm các đoạn hỗ trợ, nên cần ghi rõ cấu hình và split khi báo cáo. Loader giữ thứ tự, tiêu đề và ranh giới câu có sẵn; oracle dùng toàn bộ đoạn có title trong `supporting_facts`, không chỉ câu được đánh dấu. Không có question decomposition nên `hops` để trống. Percentile mặc định 90 cho VIMQA là lựa chọn của dự án, không phải giá trị được paper xác nhận. EM/F1 hiện dùng phép chuẩn hóa và tách token theo khoảng trắng chung cho các dataset, bao gồm loại bỏ mạo từ tiếng Anh; chưa được điều chỉnh hay xác thực riêng cho tiếng Việt.

## Giới hạn tái hiện

Đây là triển khai lại theo mô tả paper, không phải mã chính thức: Gemini thay cho reader LLaMA-3-8B trong thí nghiệm chính; cách tách câu MuSiQue dùng heuristic; title được giữ khi đưa context cho LLM; tokenizer đếm tỷ lệ nén khác tokenizer của paper. Do đó kết quả không đảm bảo khớp các con số trong bài. Các tham số, prompt, lựa chọn model và bộ dữ liệu cần được ghi rõ khi báo cáo.

Kiểm thử logic không cần API key hay tải model:

```bash
uv run python -m unittest discover -s tests -v
```
