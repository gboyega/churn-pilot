"""Customer Retention Review: a point-and-click screen for the churn-risk pilot.

Run:  streamlit run app.py
Nothing here contacts a customer. Staff review each flagged customer and record a decision.
"""
import datetime as dt

import altair as alt
import joblib
import requests
import pandas as pd
import streamlit as st

import common as c
import score_batch as sb

st.set_page_config(page_title="Customer Retention Review", page_icon="📋", layout="wide")

NAVY, BLUE, RED = "#1F3864", "#2E75B6", "#C0392B"
REQUIRED = ["customer_id", "credit_score", "country", "gender", "age", "tenure", "balance",
            "products_number", "credit_card", "active_member", "estimated_salary"]


@st.cache_resource
def load_bundle():
    path = c.OUT / "pilot_model.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_data
def load_demo():
    b = load_bundle()
    return c.load().loc[b["test_index"]]


@st.cache_data
def load_csv(name):
    return pd.read_csv(c.OUT / name)


TEMPLATE_CSV = (c.ROOT / "templates" / "customer_template.csv").read_bytes()
SAMPLE_CSV = None  # set below once the model is loaded

bundle = load_bundle()
if bundle is None:
    st.error("The model has not been trained yet. Open a terminal in this folder and run:  python train_evaluate.py")
    st.stop()

SAMPLE_CSV = load_demo()[REQUIRED].head(50).to_csv(index=False).encode()

# ---------- Sidebar ----------
st.sidebar.header("Settings")
source = st.sidebar.radio("Which customers?", ["Demo data (public dataset)", "Upload my own file"])
raw, uploaded_ok = None, True
if source.startswith("Demo"):
    raw = load_demo()
else:
    st.sidebar.download_button("Download blank template (CSV)", TEMPLATE_CSV, "customer_template.csv", "text/csv",
                               help="Three invented example rows. Replace them with your customers. Keep the column names exactly.")
    st.sidebar.download_button("Download sample file (50 demo customers)", SAMPLE_CSV, "customer_sample.csv", "text/csv",
                               help="Real rows from the public demo dataset, ready to upload to try the tool.")
    up = st.sidebar.file_uploader("Customer file (CSV)", type="csv")
    if up is None:
        uploaded_ok = False
    else:
        tmp = pd.read_csv(up)
        missing = [col for col in REQUIRED if col not in tmp.columns]
        if missing:
            st.sidebar.error("These columns are missing: " + ", ".join(missing))
            uploaded_ok = False
        else:
            raw = tmp

capacity_pct = st.sidebar.slider("How many customers can your team contact in this run?", 1, 30, int(c.CAPACITY_FRACTION * 100), format="%d%%",
                                 help="Share of all customers. The highest-priority customers are flagged first.")
control_pct = st.sidebar.slider("Share held back as a comparison group", 0, 40, int(c.CONTROL_SHARE * 100), format="%d%%",
                                help="Held-back customers are not contacted. Comparing them with contacted customers shows whether outreach really keeps customers.")
reviewer = st.sidebar.text_input("Your name (for the decision log)")

st.title("Customer Retention Review")
st.caption("Shows which customers may be about to leave, and why. Staff decide what happens next. Nothing is sent automatically.")

if not uploaded_ok:
    st.info("Upload a customer file in the sidebar, or switch to the demo data.")
    st.stop()

known = set(load_demo()["country"].unique())
unknown = sorted(set(raw["country"].dropna().astype(str).unique()) - known)
if unknown:
    n_unk = int(raw["country"].astype(str).isin(unknown).sum())
    st.warning(f"**Country not in the training data:** {', '.join(unknown)} ({n_unk:,} customers). "
               f"The model only learned from {', '.join(sorted(known))}, so for these customers the score ignores country. "
               "Other factors still count. Retrain on your own data before relying on these scores.")

ranked = sb.score(raw, bundle, capacity_pct / 100, control_pct / 100)
flagged = ranked[ranked["flagged_for_review"]].copy()
if "decisions" not in st.session_state:
    st.session_state.decisions = {}

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["1. Who to review", "2. Decide", "3. How well it works", "4. Fairness check", "5. Read me", "6. Feedback"])

# ---------- Tab 1 ----------
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers checked", f"{len(ranked):,}")
    k2.metric("Flagged for review", f"{len(flagged):,}")
    k3.metric("Average chance of leaving (flagged)", f"{flagged['churn_probability'].mean():.0%}")
    k4.metric("High-value customers flagged", f"{(flagged['value_tier'] == 'High').sum():,}")

    f1, f2 = st.columns([2, 2])
    tiers = f1.multiselect("Customer value", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    groups = f2.multiselect("Group", ["Contact", "Hold back"], default=["Contact", "Hold back"],
                            help="Hold back = comparison group. These customers are not contacted.")
    view = flagged.copy()
    view["Group"] = view["pilot_arm"].map(lambda a: "Hold back" if a.startswith("control") else "Contact")
    view = view[view["value_tier"].isin(tiers) & view["Group"].isin(groups)]
    table = pd.DataFrame({
        "Rank": view["rank"], "Customer ID": view[c.ID_COL], "Chance of leaving": view["churn_probability"] * 100,
        "Customer value": view["value_tier"], "Why flagged": view["reasons"], "Group": view["Group"],
        "Age": view["age"], "Country": view["country"], "Products": view["products_number"],
        "Active member": view["active_member"].map({1: "Yes", 0: "No"}),
    })
    st.dataframe(table, hide_index=True, width='stretch', height=420, column_config={
        "Chance of leaving": st.column_config.ProgressColumn("Chance of leaving", min_value=0, max_value=100, format="%.0f%%"),
        "Customer ID": st.column_config.NumberColumn("Customer ID", format="%d")})
    st.caption(f"Showing {len(table):,} of {len(flagged):,} flagged customers. Customers are ranked by chance of leaving, weighted by customer value.")
    st.download_button("Download review list (CSV)", ranked[sb.OUTPUT_COLS].round(4).to_csv(index=False).encode(), "ranked_review_list.csv", "text/csv")

# ---------- Tab 2 ----------
with tab2:
    st.subheader("Review one customer")
    options = flagged["rank"].tolist()
    by_rank = flagged.set_index("rank")
    pick = st.selectbox("Choose a flagged customer", options, format_func=lambda r:
                        f"#{r}  ·  ID {by_rank.loc[r, c.ID_COL]}  ·  {by_rank.loc[r, 'churn_probability']:.0%} chance of leaving  ·  {by_rank.loc[r, 'value_tier']} value")
    row = by_rank.loc[pick]
    cid = int(row[c.ID_COL])
    left, right = st.columns([1, 1])
    with left:
        st.metric("Chance of leaving", f"{row['churn_probability']:.0%}")
        st.write(f"**Customer value:** {row['value_tier']}")
        st.write("**Why this customer was flagged**")
        for reason in str(row["reasons"]).split("; "):
            st.write(f"- {reason}")
        st.caption("These are the factors that push this customer's risk above the average customer. They show patterns, not proven causes.")
    with right:
        st.write("**Customer facts**")
        st.write(f"- Age: {int(row['age'])}\n- Country: {row['country']}\n- Products held: {int(row['products_number'])}\n"
                 f"- Active member: {'Yes' if row['active_member'] == 1 else 'No'}\n- Balance: {row['balance']:,.0f}\n- Tenure: {int(row['tenure'])} years")

    st.divider()
    if row["pilot_arm"].startswith("control"):
        st.warning("**Comparison group. Do not contact this customer.** They are held back so the bank can measure whether outreach really keeps customers.")
    else:
        decision = st.radio("Your decision", ["Approve outreach", "Skip for now", "Escalate to compliance"], horizontal=True,
                            help="Approving does not send anything. Any customer message must still be approved before it goes out.")
        note = st.text_area("Note (optional)", placeholder="For example: customer recently complained, speak to branch first", key=f"note_{cid}")
        if st.button("Save decision", type="primary"):
            if not reviewer.strip():
                st.error("Enter your name in the sidebar first.")
            else:
                st.session_state.decisions[cid] = {"customer_id": cid, "rank": int(pick), "decision": decision, "note": note,
                                                   "reviewer": reviewer.strip(), "time": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
                st.success(f"Saved: {decision} for customer {cid}.")
    if cid in st.session_state.decisions:
        d = st.session_state.decisions[cid]
        st.info(f"Already recorded: **{d['decision']}** by {d['reviewer']} at {d['time']}.")

    st.subheader("Decision log")
    if st.session_state.decisions:
        log = pd.DataFrame(st.session_state.decisions.values())
        st.dataframe(log, hide_index=True, width='stretch')
        st.download_button("Download decision log (CSV)", log.to_csv(index=False).encode(), "decision_log.csv", "text/csv")
        contacted = (log["decision"] == "Approve outreach").sum()
        st.caption(f"{len(log)} decisions saved this session ({contacted} approved). The log is lost when you close the page, so download it.")
    else:
        st.caption("No decisions saved yet.")

# ---------- Tab 3 ----------
with tab3:
    st.subheader("If your team contacts the highest-risk customers, how many leavers does it reach?")
    lift = load_csv("lift_by_decile.csv")
    comp = load_csv("model_comparison.csv")
    top10 = lift.loc[lift["decile"] == 1, "cumulative_share"].iloc[0]
    top20 = lift.loc[lift["decile"] == 2, "cumulative_share"].iloc[0]
    st.write(f"On the public test data, the top 10% of customers by risk contained **{top10:.0%}** of everyone who left. The top 20% contained **{top20:.0%}**.")
    bars = alt.Chart(lift).mark_bar(color=BLUE).encode(
        x=alt.X("decile:O", title="Risk group (1 = highest predicted risk, each is 10% of customers)"),
        y=alt.Y("actual_rate:Q", title="Share who actually left", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("decile:O", title="Risk group"), alt.Tooltip("actual_rate:Q", title="Left", format=".0%")])
    line = alt.Chart(lift).mark_line(color=RED, point=True).encode(
        x="decile:O", y=alt.Y("cumulative_share:Q", title="Share of all leavers reached (cumulative)", axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("cumulative_share:Q", title="Reached so far", format=".0%")])
    st.altair_chart(alt.layer(bars, line).resolve_scale(y="independent").properties(height=340), width='stretch')
    st.caption("Blue bars: share of customers in each group who actually left. Red line: running share of all leavers reached.")
    st.write("**Model comparison (held-out test data)**")
    st.dataframe(pd.DataFrame({
        "Approach": comp["model"],
        "Of the top 10% flagged, share who left": comp["precision@10%"] * 100,
        "Of all leavers, share reached in top 10%": comp["recall@10%"] * 100,
        "Overall ranking score (ROC-AUC)": comp["roc_auc"].round(3)}),
        hide_index=True, width='stretch', column_config={
            "Of the top 10% flagged, share who left": st.column_config.NumberColumn(format="%.0f%%"),
            "Of all leavers, share reached in top 10%": st.column_config.NumberColumn(format="%.0f%%")})
    st.caption("The pilot uses logistic regression because it can explain every score. The simple rule is a strong benchmark, so the model's gain is modest.")

# ---------- Tab 4 ----------
with tab4:
    st.subheader("Are some groups flagged much more often than others?")
    fair = load_csv("fairness_slices.csv")
    names = {"gender": "Gender", "country": "Country", "age_band": "Age group"}
    which = st.radio("Group by", list(names), format_func=names.get, horizontal=True)
    f = fair[fair["slice"] == which]
    st.dataframe(pd.DataFrame({"Group": f["group"], "Customers": f["customers"].astype(int), "Flagged": f["flag_rate"] * 100,
                               "Actually left": f["actual_churn"] * 100, "Flag was right": f["precision"] * 100, "Leavers reached": f["recall"] * 100}),
                 hide_index=True, width='stretch', column_config={
        k: st.column_config.NumberColumn(format="%.0f%%") for k in ["Flagged", "Actually left", "Flag was right", "Leavers reached"]})
    st.caption("Gender is not used by the model. It appears here only to check outcomes. Groups flagged more often also left more often, "
               "but that does not prove everyone is treated fairly. Small groups give unreliable rates. Review this table before any wider rollout.")

# ---------- Tab 5 ----------
with tab5:
    st.subheader("What this tool is")
    st.write("A ranked list of customers who look most likely to leave, with the main reasons, so staff can decide who to speak to first.")
    st.subheader("What it is not")
    st.write("- It does not contact anyone. A person approves every customer message.\n"
             "- A high score is a probability, not a certainty. Some customers leave for reasons no bank can prevent.\n"
             "- The reasons show patterns, not proven causes.")
    st.subheader("Limits of the demo data")
    st.write("The demo uses a public dataset from France, Germany and Spain. It does not describe Nigerian customers. "
             "The model must be retrained on the bank's own data and checked for fairness before real use. "
             "Customer data must be handled in line with the Nigeria Data Protection Act 2023.")
    st.subheader("Using your own file")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{x}`" for x in REQUIRED) + ".")
    st.write("Choose **Upload my own file** in the sidebar to download a blank template or a 50-customer sample.")
    st.write("Accepted values: `country` = any country name. France, Germany and Spain are the ones the demo model learned from. "
             "Other countries, such as Nigeria, are accepted and scored, but the score ignores country for them and a warning is shown. `gender` = Male or Female; "
             "`credit_card` and `active_member` = 1 (yes) or 0 (no). A `churn` column is not needed.")

# ---------- Tab 6 ----------
def feedback_url():
    try:
        return st.secrets.get("FEEDBACK_URL"), st.secrets.get("FEEDBACK_SECRET", "")
    except Exception:
        return None, ""

with tab6:
    st.subheader("Tell us what you think")
    st.write("Your answers help improve the tool. Do not type customer names, IDs or other personal data in the boxes.")
    with st.form("feedback", clear_on_submit=True):
        role = st.selectbox("Your role", ["Retention / marketing", "Branch or relationship staff", "Risk or compliance",
                                          "Data or IT", "Management", "Student or academic reviewer", "Other"])
        c1, c2, c3 = st.columns(3)
        overall = c1.slider("Overall, how useful is it?", 1, 5, 4, help="1 = not useful, 5 = very useful")
        ease = c2.slider("How easy was it to use?", 1, 5, 4)
        clarity = c3.slider("How clear were the reasons?", 1, 5, 4)
        would_use = st.radio("Would you use something like this in your work?", ["Yes", "Maybe, with changes", "No"], horizontal=True)
        worked = st.text_area("What worked well?", max_chars=1000)
        improve = st.text_area("What should change or be added?", max_chars=1000)
        contact = st.text_input("Email (optional, only if you want a reply)", max_chars=200)
        website = st.text_input("Leave this empty", key="hp", label_visibility="collapsed")  # spam trap
        sent = st.form_submit_button("Send feedback", type="primary")
    if sent:
        url, secret = feedback_url()
        if website:
            st.stop()
        if not (worked.strip() or improve.strip()):
            st.error("Please add a comment in at least one box.")
        elif not url:
            st.error("Feedback collection is not switched on for this copy of the app.")
        else:
            try:
                r = requests.post(url, json={"secret": secret, "role": role, "overall": overall, "ease": ease, "clarity": clarity,
                                             "would_use": would_use, "worked": worked, "improve": improve, "contact": contact},
                                  timeout=20, allow_redirects=True)
                try:
                    reply = r.json()
                except ValueError:
                    reply = None
                if reply and reply.get("ok"):
                    st.success("Thank you. Your feedback was recorded.")
                elif reply and reply.get("error") == "unauthorised":
                    st.error("Not saved: FEEDBACK_SECRET in Streamlit does not match SECRET in the Apps Script.")
                elif reply is None and ("accounts.google.com" in r.text or "Sign in" in r.text):
                    st.error("Not saved: the Apps Script is not shared with 'Anyone'. Redeploy it with access set to Anyone.")
                elif reply is None:
                    st.error(f"Not saved: unexpected reply from Google (HTTP {r.status_code}). Check that FEEDBACK_URL ends in /exec.")
                else:
                    st.error(f"Not saved: the script returned an error: {reply.get('error')}")
            except requests.exceptions.MissingSchema:
                st.error("Not saved: FEEDBACK_URL is not a valid web address.")
            except Exception as e:
                st.error(f"The feedback could not be sent ({type(e).__name__}). Check your connection and the FEEDBACK_URL secret.")