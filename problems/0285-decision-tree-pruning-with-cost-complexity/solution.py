def compute_pruning_alphas(tree: dict) -> list:
    """
    Computes effective alpha values for cost-complexity pruning.
    
    Args:
        tree: Dictionary representing a decision tree node with keys:
              - 'samples': number of samples reaching this node
              - 'errors': misclassification count if node becomes a leaf
              - 'left': left child subtree (dict) or None
              - 'right': right child subtree (dict) or None
        
    Returns:
        List of effective alpha values for internal nodes, sorted ascending.
    """
    res = []
    def dfs(node):
        errors_sm, leafs = 0, 0
        has_left = node['left'] is not None
        has_right = node['right'] is not None
        if not has_left and not has_right:
            errors_sm += node['errors']
            leafs += 1
        if has_left:
            esm, l = dfs(node['left'])
            errors_sm += esm
            leafs += l
        if has_right:
            esm, l = dfs(node['right'])
            errors_sm += esm
            leafs += l
        if has_left or has_right:
            alpha_eff = (node['errors'] - errors_sm) / (leafs - 1)
            res.append(alpha_eff)
        return errors_sm, leafs
    dfs(tree)
    return res
        
    
