# Trading Journal — Setup Guide

## Requirements

- Windows 10 or 11
- Python 3.10 or newer — download from [https://www.python.org/downloads/](https://www.python.org/downloads/) — during installation check the box **Add python.exe to PATH**

## Installation

1. Download and unzip the project folder
2. Open the project folder
3. Hold **Shift + Right click** inside the folder → click **Open PowerShell window here**
4. Run this command to install all dependencies:

```powershell
pip install -r requirements.txt
```

## How to import your NinjaTrader trades

1. In NinjaTrader, export your trades as a **Grid CSV** file
2. Copy or move the CSV file into the **`import_folder`** inside the project
3. The app will detect and import it automatically — no command needed
4. If you drop the same file twice, duplicates are skipped automatically

## Supported instruments and point values

- ES = $50 per point
- NQ = $20 per point
- MES = $5 per point
- MNQ = $2 per point

## How to run the dashboard

1. Open PowerShell inside the project folder (**Shift + Right click** → **Open PowerShell**)
2. Run:

```powershell
py app.py
```

3. Open your browser and go to: [http://localhost:8050](http://localhost:8050)
4. The dashboard loads automatically

## How to use the dashboard

- Drop a new CSV into **`import_folder`** anytime — dashboard updates within 2 seconds
- Check/uncheck accounts at the top to filter all charts and tables
- Click any colored day on the calendar to see that day's trades
- Click **Clear day filter** to go back to all trades

## Stopping the app

Go back to PowerShell and press **Ctrl+C**

## Troubleshooting

- **If `py` command is not found:** reinstall Python and make sure to check **Add python.exe to PATH**
- **If the dashboard shows no data:** make sure your CSV is inside **`import_folder`** and the app is already running when you drop it
- **If a new CSV is not detected:** try copying the file again while the app is running
