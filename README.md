# Globussoft Assignment — Vadla Sanjay Kumar

Python-based assignment with two tasks:
1. **Task 1** — Amazon.in laptop data scraper → saves to timestamped CSV
2. **Task 2** — Drone Count Detection REST API (FastAPI + YOLOv8)

---

## Project Structure

```
globussoft-assignment/
├── task1/
│   └── amazon_scraper.py       # Scrapes Amazon.in laptops → CSV
├── task2/
│   └── main.py                 # FastAPI drone detection service
├── sample_images/
│   ├── sky1.jpg                # Sample sky image for testing
│   └── sky2.jpg                # Sample sky image for testing
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/Sanjay1318/globussoft-assignment.git
cd globussoft-assignment

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Task 1 — Amazon.in Laptop Scraper

Scrapes laptop search results from Amazon.in and stores the following fields in a timestamped CSV file:

| Field | Description |
|---|---|
| Title | Product name |
| Rating | Star rating |
| Price | Listed price in ₹ |
| Image URL | Product thumbnail URL |
| Result Type | `Ad` or `Organic` |
| Product URL | Full link to the product page |

### Run

```bash
cd task1
python amazon_scraper.py
```

Output is saved as `amazon_laptops_YYYYMMDD_HHMMSS.csv` in the same directory.

### Configuration

Edit the constants at the top of `amazon_scraper.py`:

| Variable | Default | Description |
|---|---|---|
| `MAX_PAGES` | `5` | Number of search result pages to scrape |
| `SEARCH_QUERY` | `"laptops"` | Search keyword |

> **Note:** Amazon actively blocks scrapers. If you get empty results, try changing the `User-Agent` string or using a proxy/VPN.

---

## Task 2 — Drone Count Detection API

A FastAPI service that accepts a sky image and returns detected drone information.

**Model used:** YOLOv8-nano (`yolov8n.pt`) — downloaded automatically on first run via Ultralytics.

### Run

```bash
cd task2
uvicorn main:app --reload
```

| URL | Description |
|---|---|
| http://localhost:8000 | Homepage with API overview |
| http://localhost:8000/docs | Interactive Swagger UI |
| http://localhost:8000/health | Health check |

### Endpoints

#### `GET /`
Returns a simple HTML homepage with API info and link to docs.

#### `GET /health`
```json
{ "status": "ok", "model": "yolov8n.pt" }
```

#### `POST /detect`
Upload a sky image (JPEG or PNG) to detect drones.

**Request:** `multipart/form-data` with `file` field

**Response:**
```json
{
  "bounding_boxes": [
    {
      "x1": 120.5,
      "y1": 80.2,
      "x2": 200.1,
      "y2": 160.4,
      "label": "drone",
      "class_id": 0
    }
  ],
  "confidence_scores": [0.87],
  "total_drones_detected": 1
}
```

### Test with curl

```bash
curl -X POST "http://localhost:8000/detect" \
     -F "file=@../sample_images/sky1.jpg"
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DRONE_MODEL_PATH` | `yolov8n.pt` | Path to custom trained model |
| `CONFIDENCE_THRESHOLD` | `0.25` | Minimum detection confidence (0.0 – 1.0) |

---

## Requirements

- Python 3.10+
- See `requirements.txt` for all dependencies

```
requests==2.31.0
beautifulsoup4==4.12.3
fastapi==0.111.0
uvicorn[standard]==0.29.0
python-multipart==0.0.9
ultralytics>=8.3.0
opencv-python-headless>=4.10.0.84
numpy>=2.1.0
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Web Framework:** FastAPI, Uvicorn
- **Object Detection:** Ultralytics YOLOv8
- **Image Processing:** OpenCV, NumPy
- **Scraping:** BeautifulSoup4, Requests

---

## Author

**Vadla Sanjay Kumar**
B.Tech CSE | Python Full Stack Developer Trainee

- GitHub: [github.com/Sanjay1318](https://github.com/Sanjay1318)
- LinkedIn: [linkedin.com/in/sanjaychari1318](https://linkedin.com/in/sanjaychari1318/)
