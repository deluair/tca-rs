# Empirical inputs

Verified 2026-12-30 (America/New_York). SHA-256 covers the exact bytes, including gzip headers for committed files. Counts exclude header rows.

| File | Data rows | Columns | SHA-256 |
|---|---:|---:|---|
| btc.csv.gz | 200000 | 4 | `73651a257080cb48dcfb026b2ad2c363ac385eb9b40938c0c606bbaac486ad34` |
| ff49.csv.gz | 6748 | 50 | `b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca` |

## Binance spot BTCUSDT

[2024-01-01 UTC daily aggregate trades](https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-01-01.zip), 863403 rows, eight fields. The [exchange checksum](https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-01-01.zip.CHECKSUM) and downloaded ZIP both yielded `9572fa650e2a7850e528fc6d0c3ec7874211af47947416f75004f0f95751dca3`.

Keep the first 200000 records in file order, aggregate IDs 2807759891 through 2807959890 inclusive. [Exchange schema](https://github.com/binance/binance-public-data#aggtrades) fields 6, 2, 3 and 7 (one-based) give Unix milliseconds, USDT per BTC, BTC quantity and buyer-maker flag. Map true to sell aggressor, false to buy. Remove trailing fractional zeros, retain timestamp ties. UTF-8 CSV with LF. Coverage is 1704067200000 through 1704091011105 ms. No quote, venue comparison, fee or parent-order fields are inferred.

## Kenneth R. French Data Library

[49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily CSV ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip), 202610 CRSP vintage per file header. ZIP SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. The upstream URL rolls forward.

Compressed the unchanged staged `ff49_daily_2000_2026.csv` (SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`). Date in YYYYMMDD and 49 decimal returns. Matched dates and each return to the daily **value-weighted** section divided by 100 using decimal arithmetic, 2000-01-03 through 2026-10-30. No missing observations in the extract. These are industry portfolios, not executions.
