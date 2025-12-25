def predict_churn(model, X_test):
    probs = model.predict_proba(X_test)[:,1]
    X_test['Churn_Probability'] = probs
    X_test.to_csv('outputs/churn_probability_output.csv', index=False)
    return X_test
