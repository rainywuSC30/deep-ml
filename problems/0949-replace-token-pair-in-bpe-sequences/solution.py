def replace_pair(sequences, pair, new_id):
    # Your code here
    res = []
    for seq in sequences:
        i = 0
        tmp = []
        while(i < len(seq)):
            if i < len(seq) - 1 and (seq[i], seq[i + 1]) == pair:
                tmp.append(new_id)
                i += 2
            else:
                tmp.append(seq[i])
                i += 1
        res.append(tmp)
    return res