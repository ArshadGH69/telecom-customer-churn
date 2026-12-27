"""Local cohort explorer and scoring sandbox."""
import json
import pandas as pd
import streamlit as st
from pipeline import OUT, load, score

st.set_page_config(page_title="Telecom | Churn analysis", layout="wide")
st.caption("TELECOM    /    CUSTOMER RETENTION")
st.title("Where do subscribers leave?")
st.write("Explore 8,000 fictional accounts. The prediction target is cancellation in the following month.")
if not (OUT / "pipeline.joblib").exists():
    st.info("Run python pipeline.py to generate the cohort and train the models.")
    st.stop()
df = pd.read_csv(OUT / "accounts.csv")
report = json.loads((OUT / "metrics.json").read_text())
explore, predict, benchmark = st.tabs(["Cohorts", "Risk calculator", "Model comparison"])
with explore:
    a, b = st.columns(2)
    plan = a.selectbox("Contract", ["All", "Monthly", "Annual", "Two years"])
    network = b.selectbox("Network", ["All", "Fibre", "Mobile", "DSL"])
    if plan != "All":
        df = df[df.contract == plan]
    if network != "All":
        df = df[df.network == network]
    a, b, c, d = st.columns(4)
    a.metric("Accounts", f"{len(df):,}")
    b.metric("Cancellations", int(df.churn.sum()))
    c.metric("Churn", f"{df.churn.mean():.1%}")
    d.metric("Cancelled monthly charges", f"₹{df.loc[df.churn == 1, 'monthly_bill'].sum():,.0f}")
    st.caption(f"Charges exclude {df.monthly_bill.isna().sum()} accounts without a bill on record.")
    df = df.copy()
    df["Tenure (months)"] = pd.cut(df.tenure, [0, 6, 12, 24, 36, 48, 60, 72],
                                   labels=["01–06", "07–12", "13–24", "25–36", "37–48", "49–60", "61–72"])
    groups = df.groupby("Tenure (months)", observed=True).churn.agg(["mean", "size", "sum"])
    st.subheader("Cancellation rate by tenure (%)")
    st.bar_chart(groups["mean"] * 100, color="#08766A")
    st.download_button("Download filtered accounts", df.to_csv(index=False), "cohort.csv", "text/csv")
with predict:
    st.subheader("Score a fictional subscriber")
    a, b, c = st.columns(3)
    inputs = dict(contract=a.selectbox("Plan", ["Monthly", "Annual", "Two years"]),
                  tenure=b.slider("Months subscribed", 1, 72, 8),
                  monthly_bill=c.number_input("Monthly bill (INR)", 150, 2400, 650),
                  tickets=a.slider("Support tickets", 0, 8, 1),
                  outages=b.slider("Recent outages", 0, 8, 1),
                  late_payments=c.slider("Late payments", 0, 3, 0))
    result = score(load(), inputs)
    st.metric("Estimated chance of cancellation", f"{result['probability']:.1%}")
    st.caption("This simulated score is for exploring the model. Changing a field does not establish a causal effect.")
    with st.expander("Fields held at training defaults"):
        st.write(", ".join(result["defaulted_fields"]))
with benchmark:
    st.subheader(report["selected"])
    st.write("Validation data selected the model. These three metrics use the separate test set.")
    for col, (key, value) in zip(st.columns(3), report["test"].items()):
        col.metric(key.replace("_", " ").upper(), f"{value:.4f}")
    st.write("Validation results by candidate")
    st.dataframe(pd.DataFrame(report["validation"]), hide_index=True, width="stretch")
