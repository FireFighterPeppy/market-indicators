Auto-Update Setup Guide (Zero Coding Required)

Goal: Keep your exact same phone bookmark (https://your-site.netlify.app) and have the dashboard automatically pull fresh S&P 500, RSP, and VOO data every weekday at 4:30 PM ET.

How This Works (In Plain English)

Instead of you manually downloading and dragging files every day, we will set up a free GitHub account to act as a robot assistant:

Every weekday at 4:30 PM ET, GitHub runs the Python script (update_market_indicators.py) automatically in the cloud.

That script pulls the latest closing prices for all 500 stocks, RSP, and VOO, and saves them into a file called market_data.json.

Netlify sees that fresh file, updates your existing site in about 10 seconds, and your phone bookmark stays the exact same link.

Step 1: Create a Free GitHub Account & Folder (Repository)

Go to github.com and sign up for a free account.

Once logged in, click the + icon in the top right → New repository.

Name it market-indicators.

Leave it as Public (free unlimited automation minutes) and click Create repository.

Step 2: Upload Your 3 Files

Inside your new market-indicators repository, click Add file → Create new file (or Upload files) to add these three files:

index.html

Use your current market_indicators_dashboard.html file (renamed to index.html). Make sure you also add the small live-data loader snippet at the bottom of your <script> tag so it reads market_data.json automatically when opened (I can paste that updated index.html right into your editor if you'd like).

update_market_indicators.py

Paste the Python script from our earlier chat and name the file exactly update_market_indicators.py.

.github/workflows/daily_update.yml

When creating this file, type .github/workflows/daily_update.yml as the filename (GitHub will automatically create the folders). Paste this exact text inside:

name: Daily Market Indicators Update

on:
  schedule:
    # Runs at 21:30 UTC (4:30 PM EST / 5:30 PM EDT) Monday-Friday
    - cron: '30 21 * * 1-5'
  workflow_dispatch: # Lets you click a button to run it anytime

permissions:
  contents: write

jobs:
  update-data:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: pip install yfinance pandas numpy requests lxml

      - name: Run market indicator script
        run: python update_market_indicators.py

      - name: Commit and push updated data
        run: |
          git config --global user.name "github-actions[bot]"
          git config --global user.email "github-actions[bot]@users.noreply.github.com"
          git add market_data.json sp500_weights_cache.json
          git diff --staged --quiet || git commit -m "Auto-update market data"
          git push


Click Commit changes to save each file.

Step 3: Run It Once to Test

Click the Actions tab at the top of your GitHub repository.

Click Daily Market Indicators Update on the left sidebar.

Click Run workflow → Run workflow.

Wait ~45 seconds. When the circle turns green, look back at the Code tab—you will see a brand-new market_data.json file sitting right next to index.html!

Step 4: Connect Your Existing Netlify Site (Keep Your Same Link!)

This is the key step so your phone bookmark does not change:

Log into app.netlify.com and click on your existing dashboard site.

Go to Site configuration → Build & deploy → Continuous deployment → Link site to Git.

Choose GitHub, authorize it, and pick your market-indicators repository.

Leave the build settings blank (publish directory: . or empty) and click Deploy.

Done! From now on, every weekday after the closing bell, GitHub generates fresh market_data.json, Netlify updates your exact existing URL, and your phone bookmark opens to the latest live numbers automatically.
