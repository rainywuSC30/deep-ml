
def performance_metrics(actual: list[int], predicted: list[int]) -> tuple:
    TP, TN, FP, FN = 0, 0, 0, 0
    for i, j in zip(actual, predicted):
        if j == 1 and i == 1:
            TP += 1
        elif j == 1 and i == 0:
            FP += 1
        elif j == 0 and i == 0:
            TN += 1
        elif j == 0 and i == 1:
            FN += 1
    confusion_matrix = [[TP, FN], [FP, TN]]
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP)
    recall = TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall)
    specificity = TN / (TN + FP)
    negativePredictive = TN / (TN + FN)
    return confusion_matrix, round(accuracy, 3), round(f1, 3), round(specificity, 3), round(negativePredictive, 3)
