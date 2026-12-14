import torch
from train_fd001 import CFG,CANDIDATES
from model import GRURegressor

def test_gru_architecture_and_all_candidate_outputs():
    torch.set_num_threads(1)
    for recipe in CANDIDATES:
        model=GRURegressor(14,recipe).eval()
        assert isinstance(model.recurrent,torch.nn.GRU)
        assert model.recurrent.num_layers==1 and not model.recurrent.bidirectional
        assert model.recurrent.dropout==0 and model.dropout.p==recipe['dropout']
        assert sum(p.numel() for p in model.parameters())==({16:1553,32:4641}[recipe['width']])
        x=torch.randn(3,40,14)
        with torch.no_grad():
            y=model(x)
            assert y.shape==(3,) and torch.isfinite(y).all() and (y>0).all()
            # No persistent hidden state: evaluating another window cannot change this output.
            model(torch.randn(2,40,14))
            torch.testing.assert_close(y,model(x))
