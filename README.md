# Local Crypto Market Intelligence

Ứng dụng **Local Web App + CLI Tool** chạy trực tiếp trên Windows 10/11 bằng Python. Hệ thống thu thập tin tức tiền mã hóa theo yêu cầu thủ công (ưu tiên **BTC**, **ETH** và các yếu tố **vĩ mô**), loại bỏ tin trùng lặp bằng cơ chế đa lớp trên **SQLite**, phân loại sơ bộ qua lớp **NLP Adapter** có thể hoán đổi, và dùng **Gemini API (`google-genai`)** với **Structured Output (JSON Schema)** để đánh giá tác động và tạo báo cáo thị trường có dẫn nguồn.

> **Nguyên tắc cốt lõi:** Không có cron job, không tự động quét nền, không tự gọi API phân tích nếu bạn chưa chủ động chạy lệnh CLI hoặc nhấn nút **Quét tin mới nhất** trên giao diện `localhost`. Báo cáo chỉ phục vụ tổng hợp/nghiên cứu thông tin, **không phải khuyến nghị đầu tư cá nhân**.

---

## 1. Tính năng chính

- **Hai giao diện dùng chung một pipeline (`IntelligenceService`):**
  - **CLI (`python -m app.cli ...`):** `scan`, `serve`, `history`, `report`, `doctor`, `reanalyze`.
  - **Local Web App (FastAPI + Jinja2):** Dashboard, nút **Quét tin mới nhất** có tiến trình từng bước, Báo cáo phân tầng Tier 1/2/3 có bộ lọc, Lịch sử quét, Kho bài viết & Chi tiết bài viết, trang Cấu hình & Doctor.
- **Lưu trữ SQLite & Deduplication đa lớp:**
  - Khóa chính ưu tiên `source + external_id` → URL đã chuẩn hóa (loại bỏ `utm_*`, `fbclid`, `gclid`, `ref`, `www.`, dấu `/` cuối, fragment `#...`) → hash tiêu đề chuẩn hóa + nguồn + ngày xuất bản + content prefix.
  - Theo dõi rõ vòng đời bản ghi: `discovered` → `checked` → `classified` / `filtered_out` → `analyzed` / `failed`.
  - Bài đã kiểm tra bị bỏ qua ở các lần quét sau (không gửi lặp sang Gemini). Cho phép đánh dấu thủ công (`reanalyze`) với ngoại lệ.
- **Thu thập đa nguồn tách cấu hình (`config/sources.yaml`) & cô lập lỗi:**
  - Một nguồn lỗi timeout/HTTP sẽ được ghi nhận riêng và không làm sập các nguồn còn lại.
- **NLP Adapter có thể thay thế (`app/processing/classifier.py`):**
  - Mặc định dùng `lightweight` (nhanh, chạy ngay trên máy cá nhân không tải model nặng, hỗ trợ tiếng Anh & tiếng Việt).
  - Hỗ trợ `cryptobert` (`ElKulako/cryptobert`), `finbert` (`ProsusAI/finbert` — lazy-load khi quét, tự fallback an toàn nếu chưa cài PyTorch/Transformers), `webhook` hoặc `disabled`.
- **Phân tích Gemini API với Structured Output (`google-genai`):**
  - Model cấu hình qua `.env` (`GEMINI_MODEL`, mặc định `gemini-2.5-flash`; hỗ trợ đổi sang `gemini-2.5-pro` hoặc model mới hơn mà không sửa code).
  - Bắt buộc trả JSON theo Pydantic schema `MarketIntelligenceReport` + kiểm tra grounding `article_id` trước khi lưu/render.
  - Phân tầng **Tier 1 / Tier 2 / Tier 3**, tách chiều hướng **Bullish / Bearish / Neutral/Mixed** riêng cho **BTC** và **ETH**, phân biệt **Loại 1 (ngắn hạn/tin nhiễu với chuỗi `Tin A → thị trường suy diễn B → phản ứng C → rủi ro giá`)** và **Loại 2 (tác động cấu trúc/xu hướng chính)**.
  - Có chế độ `--dry-run` và `--mock` để kiểm thử toàn luồng không tốn quota API.

---

## 2. Trạng thái các Connector dữ liệu

| Connector | Nguồn mẫu trong `config/sources.yaml` | Trạng thái | Yêu cầu |
| :--- | :--- | :--- | :--- |
| `rss` | CoinDesk, Cointelegraph, The Block, Decrypt, Federal Reserve (Monetary Policy) | **Hoạt động ngay** | Không cần API key |
| `x_api` | X (Crypto & Macro Accounts — hỗ trợ `list_id`, `usernames` hoặc `search_query`) | **Đã triển khai (cần key)** | `X_BEARER_TOKEN` (X API v2 chính thức) + đặt `enabled: true` |
| `cryptoquant_api` | CryptoQuant BTC Exchange Flows | **Đã triển khai (cần key)** | `CRYPTOQUANT_API_KEY` + đặt `enabled: true` |
| `unsupported` | Folo.in | **Chưa hỗ trợ** | Không scrape sau đăng nhập/paywall. Nếu có RSS/API hợp lệ, đổi `connector: rss` và điền `url` |

---

## 3. Yêu cầu hệ thống & Cài đặt trên Windows 10/11

- **Hệ điều hành:** Windows 10 / Windows 11 (64-bit).
- **Python:** Python **3.10 – 3.13** (đã kiểm thử thực tế trên **Python 3.12.10**).

### Bước 1: Mở PowerShell trong thư mục dự án

```powershell
cd C:\path\to\crypto-market-intel
python --version
```

### Bước 2: Tạo virtual environment và cài đặt thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

*(Tùy chọn — chỉ cài nếu bạn muốn chạy model Hugging Face cục bộ như CryptoBERT/FinBERT và máy có đủ RAM/ổ đĩa ~3–4 GB):*

```powershell
python -m pip install -r requirements-nlp.txt
```

### Bước 3: Tạo file `.env` và điền API key

```powershell
Copy-Item .env.example .env
notepad .env
```

Điền `GEMINI_API_KEY` của bạn (lấy từ Google AI Studio):

```dotenv
GEMINI_API_KEY=your_real_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# Tùy chọn (chỉ cần nếu bật nguồn tương ứng trong config/sources.yaml)
X_BEARER_TOKEN=
CRYPTOQUANT_API_KEY=

# Local server mặc định chỉ bind 127.0.0.1
APP_HOST=127.0.0.1
APP_PORT=8000
DATABASE_URL=sqlite:///./data/crypto_intel.db

# NLP engine: lightweight (mặc định nhẹ) | cryptobert | finbert | webhook | disabled
NLP_ENGINE=lightweight
```

> **Bảo mật:** Không bao giờ commit file `.env` hay file database `data/*.db` lên Git. Cả hai đã được khai báo trong `.gitignore`.

### Bước 4: Kiểm tra cấu hình bằng `doctor`

```powershell
python -m app.cli doctor
```

---

## 4. Hướng dẫn vận hành (CLI & Local Web App)

### Cách 1: Một lệnh duy nhất (`start.bat`)

Từ **PowerShell** hoặc **CMD** trong thư mục dự án (hoặc double-click trực tiếp `start.bat`):

```powershell
# Khởi động 1 bước: tự kiểm tra .venv/.env, chạy doctor và mở Local Web App (KHÔNG tự quét tin)
.\start.bat

# Tùy chọn: quét thủ công 1 lần rồi mở Web UI luôn
.\start.bat --scan         # Quét thật bằng Gemini (cần GEMINI_API_KEY trong .env)
.\start.bat --mock         # Quét RSS thật + báo cáo mô phỏng (không tốn quota)
.\start.bat --dry-run      # Chỉ thu thập + dedup + NLP rồi mở Web UI

# Gọi nhanh mọi lệnh CLI khác qua cùng 1 điểm vào
.\start.bat doctor
.\start.bat scan
.\start.bat history
.\start.bat report
.\start.bat test
```

> **Lưu ý trên Windows:** Không gõ chữ `start` trần không có `.\` hay `.bat` vì cả CMD (`START`) lẫn PowerShell (`Start-Process`) đều dành riêng từ khóa `start` cho lệnh hệ thống. Hãy dùng `.\start.bat` (hoặc `python -m app.cli start`). `run.bat` và `.\run.ps1` vẫn hoạt động và tự gọi thẳng sang `start.bat`.

### Cách 2: Chạy trực tiếp bằng CLI

```powershell
# Kiểm tra hệ thống & trạng thái nguồn
python -m app.cli doctor

# Quét thật và phân tích bằng Gemini API (yêu cầu GEMINI_API_KEY trong .env)
python -m app.cli scan

# Quét thử không gọi Gemini (chỉ thu thập + dedup + NLP)
python -m app.cli scan --dry-run

# Quét và tạo báo cáo mô phỏng ngoại tuyến (kiểm thử toàn luồng không tốn API)
python -m app.cli scan --mock

# Thử phân tích lại các bài từng lỗi ở lượt trước
python -m app.cli scan --retry-failed

# Chỉ quét một nguồn cụ thể
python -m app.cli scan --source coindesk_rss

# Xem lịch sử các lượt quét
python -m app.cli history

# In báo cáo Markdown mới nhất (hoặc theo Run ID)
python -m app.cli report
python -m app.cli report run_20261202_160000_ab1234

# Đánh dấu thủ công một bài viết để phân tích lại ở lượt quét tới
python -m app.cli reanalyze 12

# Khởi động giao diện Local Web App
python -m app.cli serve --open
```

---

## 5. Tùy chỉnh nguồn dữ liệu (`config/sources.yaml`)

Mọi nguồn được khai báo trong `config/sources.yaml`. Để thêm một RSS feed mới, thêm mục tương tự:

```yaml
  - id: bitcoin_magazine_rss
    name: Bitcoin Magazine
    group: news
    connector: rss
    enabled: true
    url: https://bitcoinmagazine.com/.rss/full/
    max_articles: 20
    timeout_seconds: 20
    lookback_hours: 72
    priority_assets: [BTC]
```

Để bật **X API v2**, thêm `X_BEARER_TOKEN` vào `.env`, sau đó sửa mục `x_crypto_kols` trong `config/sources.yaml` thành `enabled: true` và điền `list_id`, `usernames` hoặc `search_query`.

---

## 6. Chạy kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 7. Ghi chú về giới hạn kỹ thuật & Xử lý sự cố

1. **Giới hạn Deduplication:** Không hệ thống nào có thể bảo đảm tuyệt đối 100% tin mới nếu nguồn phát đồng thời đổi `guid/external_id`, đổi đường dẫn URL và viết lại hoàn toàn tiêu đề. Ứng dụng giảm tối đa trùng lặp bằng 4 lớp fingerprint (`dedup_key`, `url_fingerprint`, `title_fingerprint`, `content_fingerprint`) và cung cấp nút/lệnh `reanalyze` cho ngoại lệ thủ công.
2. **Gemini API & Model:** Phiên bản này dùng SDK chính thức `google-genai` (`>=1.0.0`) với `gemini-2.5-flash` mặc định. Nếu Google cập nhật tên model trong tương lai, chỉ cần sửa `GEMINI_MODEL` trong `.env`.
3. **Lỗi PowerShell ExecutionPolicy khi chạy `.ps1`:** Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` hoặc dùng `run.bat` / `.\.venv\Scripts\python.exe -m app.cli ...`.
4. **Lỗi thiếu `GEMINI_API_KEY` hoặc hết quota (429):** Các bài đã thu thập vẫn được giữ nguyên trong SQLite ở trạng thái `failed` (không tạo báo cáo giả). Sau khi cập nhật key hoặc hết giới hạn quota, chạy `python -m app.cli scan --retry-failed` hoặc tích chọn *"Thử phân tích lại bài từng lỗi"* trên Web UI.
