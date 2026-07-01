# Face Recognition Microservice

Internal FastAPI service for face encoding & verification, called by Laravel over HTTP.
Runs on `127.0.0.1:5000` — not meant to be exposed to the public internet directly.

## Endpoints

- `GET /health` — health check
- `POST /encode` — form-data: `file` (image), `x_api_key` -> returns embedding array
- `POST /verify` — form-data: `file` (image), `stored_encoding` (JSON array string), `x_api_key` -> returns match result

## VPS Setup (Ubuntu/Debian)

```bash
sudo mkdir -p /opt/face-recognition-service
sudo chown $USER:$USER /opt/face-recognition-service
cp -r * /opt/face-recognition-service/
cd /opt/face-recognition-service

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
nano .env   # set a strong API_KEY, adjust MODEL_NAME if needed

sudo mkdir -p /var/log/face-service
sudo chown www-data:www-data /var/log/face-service

sudo mkdir -p /tmp/face-service
sudo chown www-data:www-data /tmp/face-service
```

## Run manually (for testing)

```bash
source venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 5000 --reload
```

Test:
```bash
curl -X POST http://127.0.0.1:5000/encode \
  -F "file=@/path/to/face.jpg" \
  -F "x_api_key=your-api-key"
```

## Run as a systemd service (production)

```bash
sudo cp face-service.service /etc/systemd/system/
sudo chown -R www-data:www-data /opt/face-recognition-service
sudo systemctl daemon-reload
sudo systemctl enable face-service
sudo systemctl start face-service
sudo systemctl status face-service
```

Logs:
```bash
sudo journalctl -u face-service -f
tail -f /var/log/face-service/app.log
```

## Nginx reverse proxy (optional, if Laravel is on a different server)

Only do this if Laravel calls this service over the network instead of localhost.
Protect it — never expose port 5000 publicly without this + firewall rules.

```nginx
server {
    listen 443 ssl;
    server_name face-service.yourdomain.com;

    ssl_certificate     /etc/letsencrypt/live/face-service.yourdomain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/face-service.yourdomain.com/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        client_max_body_size 10M;
    }
}
```

Also restrict access at firewall level (UFW) so only your Laravel server's IP can hit it,
or keep both services on the SAME VPS and only bind to 127.0.0.1 (recommended — simplest and safest).

## Threshold tuning

`MATCH_THRESHOLD` in `.env` controls how strict matching is. Lower = stricter (more false rejects),
higher = looser (more false accepts — security risk). Test with:
- Same person, different lighting/angle (should match)
- Different people (should NOT match)
- Adjust until you get zero false-accepts on your test set, then check false-reject rate is acceptable.

Typical starting points (Facenet, raw embedding, euclidean distance): 8–11.
Always tune with your own real test images before production use.

## Security notes

- Keep this service on `127.0.0.1` only if Laravel runs on the same VPS — do not expose publicly.
- `API_KEY` is a shared secret between Laravel and this service — store it in Laravel's `.env`, never commit it.
- This service does NOT do liveness detection. A printed photo or video replay could pass verification.
  Add liveness checks on the Flutter side (e.g. blink detection, random head-turn prompts) before
  sending the frame here, especially since this is used for login.
- Rate-limit the `/verify` endpoint on the Laravel side (throttle middleware) to slow down brute-force attempts.
