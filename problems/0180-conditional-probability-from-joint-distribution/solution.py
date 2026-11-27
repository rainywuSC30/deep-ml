def conditional_probability(joint_distribution: dict) -> float:
    """
    Compute conditional probability P(A|B) from a joint probability distribution.

    Args:
        joint_distribution (dict): dictionary with keys ('A','B'), ('A','`B'), ('`A','B'), ('`A','`B')

    Returns:
        float: Conditional probability P(A|B)
    """
    P_AB = joint_distribution[('A','B')]
    P_AcB = joint_distribution[('`A','B')]
    return P_AB / (P_AB + P_AcB)