def treatment_effect(hospitals):
    weighted_difference = 0.0
    total_patients = 0

    for treated_recovered, treated_total, untreated_recovered, untreated_total in hospitals:
        if treated_total <= 0 or untreated_total <= 0:
            raise ValueError("Each hospital must have patients in both groups.")

        difference = (
            treated_recovered / treated_total
            - untreated_recovered / untreated_total
        )
        hospital_size = treated_total + untreated_total
        weighted_difference += hospital_size * difference
        total_patients += hospital_size

    if total_patients == 0:
        raise ValueError("At least one hospital is required.")

    return weighted_difference / total_patients