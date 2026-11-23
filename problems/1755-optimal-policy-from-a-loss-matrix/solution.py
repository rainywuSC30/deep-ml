import numpy as np

def expected_losses(posterior, loss):
    return posterior @ loss

def bayes_policy(posterior, loss):
    return np.argmin(expected_losses(posterior, loss), axis=1)

def covid_table(prevalence, sens, spec, drug_cost, qaly_young=60.0, qaly_old=10.0):
    # sens : 1是p(阳性|感染)， spec: 1是 p(阴性| 未感染)
    rows = []
    cost_drugs = float(drug_cost)
    test_likelihood = (
        (1 - sens, spec), # 阴性：感染时的概率、未感染时的概率
        (sens, 1 - spec)  # 阳性：感染时的概率、未感染时的概率
    )
    for test, (p_test_if_covid, p_test_if_no_covid) in enumerate(test_likelihood):
        joint_covid = prevalence * p_test_if_covid
        p_test = joint_covid + (1 - prevalence) * p_test_if_no_covid
        if p_test == 0:
            raise ValueError
        p_covid = float(joint_covid / p_test) # p(感染 | 测试)
        for age, qaly in enumerate((qaly_young, qaly_old)):
            cost_nothing = float(p_covid * qaly)
            action = int(cost_drugs < cost_nothing)
            rows.append([test, age, p_covid, cost_nothing, cost_drugs, action])
    return rows
        