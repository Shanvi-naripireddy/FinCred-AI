import { useState } from "react";
import "./App.css";

function App() {
  const [form, setForm] = useState({
    credit_limit: 50000,
    repay_status_sep: 0,
    repay_status_aug: 0,
    repay_status_jul: 0,
    repay_status_jun: 0,
    repay_status_may: 0,
    repay_status_apr: 0,
    bill_sep: 0,
    bill_aug: 0,
    bill_jul: 0,
    bill_jun: 0,
    bill_may: 0,
    bill_apr: 0,
    payment_sep: 0,
    payment_aug: 0,
    payment_jul: 0,
    payment_jun: 0,
    payment_may: 0,
    payment_apr: 0,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleChange = (e) => {
    setForm({
      ...form,
      [e.target.name]: Number(e.target.value),
    });
  };

  const assessRisk = async () => {
    setLoading(true);
    setResult(null);

    try {
      const response = await fetch(
  "https://fincred-ai.onrender.com/api/v1/assessment",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(form),
        }
      );

      if (!response.ok) {
        throw new Error("Assessment failed");
      }

      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error(error);
      alert(
        "Could not connect to the backend. Make sure FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const repaymentFields = [
    ["repay_status_sep", "September"],
    ["repay_status_aug", "August"],
    ["repay_status_jul", "July"],
    ["repay_status_jun", "June"],
    ["repay_status_may", "May"],
    ["repay_status_apr", "April"],
  ];

  const billFields = [
    ["bill_sep", "September"],
    ["bill_aug", "August"],
    ["bill_jul", "July"],
    ["bill_jun", "June"],
    ["bill_may", "May"],
    ["bill_apr", "April"],
  ];

  const paymentFields = [
    ["payment_sep", "September"],
    ["payment_aug", "August"],
    ["payment_jul", "July"],
    ["payment_jun", "June"],
    ["payment_may", "May"],
    ["payment_apr", "April"],
  ];

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>FinCred AI</h1>
          <p>AI-Powered Credit Risk Assessment</p>
        </div>

        <div className="status">
          <span></span>
          Model Online
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <div>
            <p className="eyebrow">CREDIT INTELLIGENCE</p>
            <h2>Assess credit risk<br />with AI.</h2>
            <p className="subtitle">
              Analyze repayment behavior, credit utilization and
              payment history to generate an explainable risk assessment.
            </p>
          </div>

          <div className="model-card">
            <div className="model-icon">AI</div>
            <h3>XGBoost</h3>
            <p>Explainable Risk Model</p>
            <div className="accuracy">ROC-AUC 0.771</div>
          </div>
        </section>

        <div className="dashboard">
          <section className="form-card">
            <div className="card-header">
              <div>
                <h3>Customer Information</h3>
                <p>Enter the customer's financial information.</p>
              </div>
            </div>

            <div className="field-group">
              <label>Credit Limit</label>
              <input
                type="number"
                name="credit_limit"
                value={form.credit_limit}
                onChange={handleChange}
              />
            </div>

            <h4>Repayment Status</h4>
            <p className="hint">
              -2 = no consumption, -1 = paid duly, 0 = revolving credit,
              positive values = payment delay.
            </p>

            <div className="grid">
              {repaymentFields.map(([name, label]) => (
                <div className="field-group" key={name}>
                  <label>{label}</label>
                  <input
                    type="number"
                    name={name}
                    value={form[name]}
                    onChange={handleChange}
                  />
                </div>
              ))}
            </div>

            <h4>Monthly Bills</h4>

            <div className="grid">
              {billFields.map(([name, label]) => (
                <div className="field-group" key={name}>
                  <label>{label}</label>
                  <input
                    type="number"
                    name={name}
                    value={form[name]}
                    onChange={handleChange}
                  />
                </div>
              ))}
            </div>

            <h4>Monthly Payments</h4>

            <div className="grid">
              {paymentFields.map(([name, label]) => (
                <div className="field-group" key={name}>
                  <label>{label}</label>
                  <input
                    type="number"
                    name={name}
                    value={form[name]}
                    onChange={handleChange}
                  />
                </div>
              ))}
            </div>

            <button
              className="assess-btn"
              onClick={assessRisk}
              disabled={loading}
            >
              {loading ? "Analyzing..." : "Assess Credit Risk →"}
            </button>
          </section>

          <section className="result-card">
            {!result ? (
              <div className="empty-result">
                <div className="empty-icon">◎</div>
                <h3>Risk Assessment</h3>
                <p>
                  Enter customer information and click
                  <strong> Assess Credit Risk </strong>
                  to generate an AI-powered assessment.
                </p>
              </div>
            ) : (
              <>
                <p className="eyebrow">ASSESSMENT RESULT</p>

                <div className={`risk-badge ${result.risk_level?.toLowerCase()}`}>
                  {result.risk_level}
                </div>

                <div className="risk-score">
                  <span>Risk Score</span>
                  <strong>{result.risk_score}</strong>
                </div>

                <div className="probability">
                  <span>Probability of Default</span>
                  <strong>
                    {(result.probability_of_default * 100).toFixed(2)}%
                  </strong>
                </div>

                <div className="recommendation">
                  <span>Recommendation</span>
                  <strong>{result.recommendation}</strong>
                </div>

                <h3>Top Risk Factors</h3>

                <div className="factors">
                  {result.top_factors?.map((factor, index) => (
                    <div className="factor" key={index}>
                      <div>
                        <strong>{factor.feature}</strong>
                        <p>Value: {factor.value}</p>
                      </div>

                      <span>
                        +{Number(factor.impact).toFixed(3)}
                      </span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </section>
        </div>
      </main>
    </div>
  );
}

export default App;