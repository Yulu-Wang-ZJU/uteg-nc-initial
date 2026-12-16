def inputs(data, arm):
    return data[arm]

def newnet(seed, dim=5):
    torch.manual_seed(seed)
    net = TT(CONFIGS['TT-SMALL'], seed)
    ix = {5: [1, 2, 3, 4, 5], 4: [2, 3, 4, 5], 3: [3, 4, 5]}[dim]
    net.val = nn.Parameter(net.val[ix].detach().clone())
    net.feat = nn.Parameter(net.feat[ix].detach().clone())
    return net
