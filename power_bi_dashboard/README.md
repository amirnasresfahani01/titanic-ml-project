# Titanic Survival: Power BI dashboard

Who survived the Titanic? Slicers for class, sex and port update every number and chart.

**Status:** the project files pass Microsoft's published schemas. The dashboard has not yet been checked in Power BI Desktop.

## Open it

1. Install the free Power BI Desktop on Windows.
2. Open `TitanicSurvival.pbip`.
3. Select **Refresh**. The data is stored inside the project, so no connection or login is needed.

## Check the numbers

With no filters selected, the dashboard should show:

| Measure | Value |
| --- | ---: |
| Total Passengers | 891 |
| Survivors | 342 |
| Survival Rate | 38.4% |
| Median Fare | £14.45 |

## Source

[`data/titanic.csv`](../data/titanic.csv), without names, tickets and cabins. This dashboard explores the data; the model results are in the [main README](../README.md).
