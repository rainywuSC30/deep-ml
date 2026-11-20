import math
from collections import Counter, defaultdict

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    n = len(labels)
    cnt = Counter(labels)
    H = 0
    for x, c in cnt.items():
        p = c / n 
        H -= p * math.log2(p)
    return H

def split_by_attr(examples: list[dict], attr: str)->dict:
    grps = defaultdict(list)
    for d in examples:
        grps[d[attr]].append(d)
    return grps

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    n = len(examples)
    pa_entropy = calculate_entropy([e[target_attr] for e in examples])
    sons_entropy = 0.0
    grps = split_by_attr(examples, attr)
    for lst in grps.values():
        labels = [row[target_attr] for row in lst]
        sons_entropy += len(lst) / n *  calculate_entropy(labels)
    return pa_entropy - sons_entropy
    

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    labels = [row[target_attr] for row in examples]
    counts = Counter(labels)
    return min(counts, key=lambda x: (-counts[x], x)) # 最多，字典序最小

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    # 1. 标签全相同，直接返回这个标签
    first_labels = examples[0][target_attr]
    if all(row[target_attr] == first_labels for row in examples):
        return first_labels
    # 2. 没有剩余特征，用当前组的多数类别作为预测。
    if not attributes:
        return majority_class(examples, target_attr)
    # 3. 选信息增益最大的特征。并列时，max 选列表中先出现的。
    best_attr = max(
        attributes,
        key=lambda attr: calculate_information_gain(examples, attr, target_attr)
    )
    remaining = [attr for attr in attributes if attr != best_attr]
    # 4. 按选中特征的取值分组。
    grps = defaultdict(list)
    for row in examples:
        value = row[best_attr]
        grps[value].append(row)
    # 5. 按字母顺序生成分支，为每组递归建树。
    branches = {}
    for value in sorted(grps):
        branches[value] = learn_decision_tree(
            grps[value], remaining, target_attr
        )
    return {best_attr: branches}

    
    
