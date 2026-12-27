# Explore the cohort in Power BI

Run `python pipeline.py` and use **Get data → Text/CSV** to load `output/accounts.csv` as **accounts**. Treat `account_id` as a key. Use whole numbers for churn and tenure, decimal numbers for monthly_bill and preserve empty bills as blanks. Add each measure separately in the model.

```dax
Accounts = COUNTROWS(accounts)
```

```dax
Cancellations = SUM(accounts[churn])
```

```dax
Churn rate = DIVIDE([Cancellations], [Accounts])
```

```dax
Known cancelled MRR =
    CALCULATE(SUM(accounts[monthly_bill]), accounts[churn] = 1)
```

```dax
Missing charges = COUNTBLANK(accounts[monthly_bill])
```

For a cohort page, add cards for accounts, cancellations, churn rate and known cancelled MRR. Use contract and network slicers and a stacked column chart of account counts by tenure band and churn. For a calculated column matching the SQLite analysis use:

```dax
Tenure band =
    SWITCH(TRUE(), accounts[tenure] < 12, "01-11 months",
                    accounts[tenure] <= 36, "12-36 months", "37-72 months")
```

The unfiltered table should contain 8,000 accounts and 1,932 cancellations. Format the churn rate as a percentage. Cross-check network, contract and tenure groups against [the grouped SQL results](segments.csv). Known cancelled MRR sums available monthly bills for cancelled accounts. It is not a prediction of future losses.

This guide supplies DAX and the report design. The included runnable dashboard is in Streamlit.
