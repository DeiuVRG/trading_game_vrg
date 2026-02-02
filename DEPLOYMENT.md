# Trading Game - Deployment Guide

## Quick Start (Local)

```bash
cd /path/to/trading_game
python3 main.py
```

Select from menu:
- **1** - Run demo (component testing)
- **2** - Run mini-game (3 players, 6 months)
- **3** - Exit

## Prerequisites

```bash
pip3 install -r requirements.txt
```

Required packages:
- numpy
- pandas
- scikit-learn
- yfinance (for real market data)
- torch (optional, for deep learning player)

---

## Deployment Options for 24/7 Server

### Option 1: Simple Background Process (nohup)

The simplest way to run in background:

```bash
cd /path/to/trading_game
nohup python3 main.py > output.log 2>&1 &

# Check if running
ps aux | grep main.py

# View logs
tail -f output.log

# Stop the process
pkill -f "python3 main.py"
```

### Option 2: Screen/Tmux Session (Recommended for Monitoring)

Using `screen`:

```bash
# Install screen
sudo apt install screen  # Ubuntu/Debian
sudo yum install screen  # CentOS/RHEL
brew install screen      # macOS

# Create a new session
screen -S trading_game

# Run the game
cd /path/to/trading_game
python3 main.py

# Detach from session: Press Ctrl+A, then D

# Reattach to session
screen -r trading_game

# List all sessions
screen -ls
```

Using `tmux`:

```bash
# Install tmux
sudo apt install tmux

# Create session
tmux new -s trading_game

# Run the game
python3 main.py

# Detach: Press Ctrl+B, then D

# Reattach
tmux attach -t trading_game
```

### Option 3: Systemd Service (Most Robust for Linux)

Create service file `/etc/systemd/system/trading-game.service`:

```ini
[Unit]
Description=Trading Game Simulation
After=network.target

[Service]
Type=simple
User=your_username
Group=your_group
WorkingDirectory=/path/to/trading_game
ExecStart=/usr/bin/python3 /path/to/trading_game/main.py
Restart=on-failure
RestartSec=10
StandardOutput=append:/var/log/trading-game.log
StandardError=append:/var/log/trading-game-error.log

[Install]
WantedBy=multi-user.target
```

Commands:

```bash
# Reload systemd
sudo systemctl daemon-reload

# Enable auto-start on boot
sudo systemctl enable trading-game

# Start the service
sudo systemctl start trading-game

# Check status
sudo systemctl status trading-game

# View logs
journalctl -u trading-game -f

# Stop the service
sudo systemctl stop trading-game

# Restart
sudo systemctl restart trading-game
```

### Option 4: Docker (Portable)

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python3", "main.py"]
```

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  trading-game:
    build: .
    container_name: trading-game
    restart: unless-stopped
    volumes:
      - ./logs:/app/logs
      - ./data:/app/data
    environment:
      - PYTHONUNBUFFERED=1
```

Commands:

```bash
# Build and run
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down

# Rebuild after changes
docker-compose up -d --build
```

### Option 5: Cron Job (Scheduled Execution)

For running at specific times:

```bash
# Edit crontab
crontab -e

# Add line (example: run daily at 9:00 AM)
0 9 * * * cd /path/to/trading_game && /usr/bin/python3 main.py >> /var/log/trading-game.log 2>&1

# Run every Monday at 6:00 AM
0 6 * * 1 cd /path/to/trading_game && /usr/bin/python3 main.py >> /var/log/trading-game.log 2>&1
```

---

## Configuration

### Using Real Market Data

Edit `main.py` line 165:

```python
training, validation, test, market_data = load_game_data(
    symbols=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META'],
    use_mock=False  # Change to False for real Yahoo Finance data
)
```

### Full 24-Month Simulation

Comment out lines 194-201 in `main.py`:

```python
# Remove or comment these lines:
# original_months = 24
# from config import settings
# settings.GAME_PARAMETERS.VALIDATION_MONTHS = 6
# ...
# settings.GAME_PARAMETERS.VALIDATION_MONTHS = original_months
```

### Custom Symbols

Modify the symbols list:

```python
symbols=['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA', 'AMD', 'META', 'AMZN']
```

### Custom Players

Add more players in `main.py`:

```python
from players.deep_learning_player import DeepLearningPlayer

players = [
    RandomForestPlayer("RF_Conservative", n_estimators=50),
    RandomForestPlayer("RF_Aggressive", n_estimators=200),
    GeneticPlayer("GA_Standard", population_size=50, generations=100),
    DeepLearningPlayer("LSTM_Player", hidden_size=128),
]
```

---

## Monitoring

### Log Files

```bash
# Real-time monitoring
tail -f output.log

# Search for errors
grep -i "error" output.log

# Last 100 lines
tail -n 100 output.log
```

### Process Monitoring

```bash
# Check if running
ps aux | grep trading

# Memory usage
top -p $(pgrep -f main.py)

# Using htop
htop -p $(pgrep -f main.py)
```

---

## Troubleshooting

### Common Issues

1. **Module not found**
   ```bash
   pip3 install -r requirements.txt
   ```

2. **Permission denied**
   ```bash
   chmod +x main.py
   ```

3. **Python not found**
   ```bash
   # Check Python installation
   which python3

   # Use full path in systemd/cron
   /usr/bin/python3
   ```

4. **yfinance rate limiting**
   - Add delays between requests
   - Use mock data for testing

5. **Out of memory**
   - Reduce number of symbols
   - Reduce player count
   - Use smaller model parameters

---

## File Structure

```
trading_game/
├── main.py              # Entry point
├── requirements.txt     # Dependencies
├── config/
│   └── settings.py      # Configuration
├── core/
│   ├── crupier.py       # Game coordinator
│   ├── portfolio.py     # Portfolio management
│   └── ...
├── players/
│   ├── random_forest_player.py
│   ├── genetic_player.py
│   └── deep_learning_player.py
├── game/
│   └── engine.py        # Game engine
├── data/
│   └── loader.py        # Data loading
├── metrics/
│   └── risk_adjusted.py # Performance metrics
└── validation/
    └── stress_testing.py
```

---

## Support

For issues or questions, check:
- Error logs in `output.log`
- System logs via `journalctl`
- Python traceback for debugging
