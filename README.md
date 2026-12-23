# MEXC Paper Lab

Compare two paper-trading bots on public MEXC futures data. Both track BTC, ETH, SOL and XRP against USDT using completed four-hour candles. Neither entry point submits orders or needs exchange credentials.

## Experiment

Both variants require volume of at least 1.8 times its moving average for long entries. BotD18 also checks whether BTC closed above its trend EMA before allowing a long in ETH, SOL or XRP. This extra check leaves BTC entries and shorts unchanged.

| Variant | BTC trend filter | State directory |
| --- | --- | --- |
| BotC18 | Off | BotC18/forward/ |
| BotD18 | On | BotD18/forward/ |

The two directories are independent snapshots. Run them in separate processes to keep imports and simulated portfolios isolated. For a comparison, start both with fresh state in the same candle and compare decisions for matching timestamps.

## Quick start

From the repository root in Windows PowerShell with Python 3.12 installed, create an isolated environment and run the offline tests.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Run the tests from each variant directory as shown below.

~~~powershell
Push-Location BotC18
..\.venv\Scripts\python.exe -m unittest discover -s tests
Pop-Location
Push-Location BotD18
..\.venv\Scripts\python.exe -m unittest discover -s tests
Pop-Location
~~~

For a single cycle with network access, run either command from the repository root.

~~~powershell
.\.venv\Scripts\python.exe BotC18/BotC18.py --once
.\.venv\Scripts\python.exe BotD18/BotD18.py --once
~~~

Omit the --once flag to poll every 60 seconds. Each run writes local simulation state. Read forward/status.json inside the selected variant for the latest cycle, errors and positions. To stop a running D instance from a second PowerShell window at the repository root, run the following command. Substitute BotC18 to stop C.

~~~powershell
New-Item -ItemType File -Path BotD18/forward/STOP -Force
~~~

## Implementation and limits

- paper6.py defines paper settings and coordinates the polling loop. public6.py reads public market data.
- strategy.py and signals.py calculate indicators and filter entries. variant.py selects the filter.
- paper_trader.py models positions and funding. The tests cover funding and signal filters.
- Public data may be unavailable or delayed. Simulated fills and fees can differ from actual execution. This repository includes no performance claims or historical portfolios.

Keep credentials and local state out of commits. Review changes to the shared logic in both directories together.

## License

[MIT](LICENSE)
