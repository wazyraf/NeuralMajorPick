# Hybrid Deployment Runbook (Windows Laptop + On-Demand Debian/CasaOS Server)

This project runs as a single Python + Streamlit app (`app_v4.py`). Use your Windows laptop between tournaments and spin up the Docker container **on-demand** on your Debian + CasaOS home server (4 GB RAM) only during active events.

---

## 1. Local Execution (Windows Laptop)

```powershell
# From the repository root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Validate data before launching
python scripts\validate_data.py

# Run Streamlit locally
streamlit run app_v4.py
```

Open `http://localhost:8501` in your browser.

---

## 2. On-Demand Execution (Debian + CasaOS Home Server, 4 GB RAM)

The `docker-compose.yml` uses `profiles: ["on-demand"]`, `restart: "no"`, a `1536m` memory cap, and bind mounts `./data:/app/data` and `./config:/app/config` so Live Match Input edits persist on disk. When stopped, the container consumes **0 RAM and 0 CPU**.

### First-Time Setup on the Server
```bash
git clone https://github.com/wazyraf/NeuralMajorPick.git
cd NeuralMajorPick
# Build image once (takes ~1-2 min)
docker compose --profile on-demand build
```

### Start Before a Tournament Day
```bash
cd ~/NeuralMajorPick
git pull --ff-only
docker compose --profile on-demand up -d
```
Access from any device on your LAN (phone, tablet, laptop) at `http://<SERVER-LAN-IP>:8501`.

### Stop After Matches Finish (Zero Idle Footprint)
```bash
cd ~/NeuralMajorPick
docker compose --profile on-demand down
```

### Optional: One-Click Start/Stop in CasaOS or Home Assistant
- **CasaOS:** Import `docker-compose.yml` as a Custom App (or create a simple shell alias/script on the host) and toggle Start/Stop only on match days.
- **Home Assistant (`shell_command`):**
  ```yaml
  shell_command:
    cs2_predictor_start: "ssh user@debian-server 'cd ~/NeuralMajorPick && docker compose --profile on-demand up -d'"
    cs2_predictor_stop: "ssh user@debian-server 'cd ~/NeuralMajorPick && docker compose --profile on-demand down'"
  ```

---

## 3. Clean Git Sync Routine for `data/*.csv` (Zero Merge Conflicts)

Follow the **Single-Writer Rule**: never edit `data/*.csv` simultaneously on both laptop and server without syncing first.

### After Logging Live Matches on the Server
```bash
cd ~/NeuralMajorPick
python3 scripts/validate_data.py
git status
git add data/
git commit -m "data: log <Event> <Stage> results"
git push origin main   # or your working branch
```

### Before Starting Work on the Laptop (or Vice Versa)
```bash
git pull --rebase origin main
```

### If You Ever Hit a CSV Conflict
1. **Never force-push.**
2. Keep both sets of new rows (all CSVs are append-oriented except in-place map pool updates), resolve manually, and run:
   ```bash
   python3 scripts/validate_data.py
   ```
   before committing.
