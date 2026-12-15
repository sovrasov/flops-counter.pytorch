import pytest
import torch
import torch.nn as nn

from ptflops import get_model_complexity_info


class SharedLinearModel(nn.Module):
    def __init__(self, calls):
        super().__init__()
        self.linear = nn.Linear(3, 3, bias=False)
        self.alias = nn.Sequential(self.linear)
        self.calls = calls

    def forward(self, x):
        x = self.linear(x)
        return self.alias(x) if self.calls == 2 else x


@pytest.mark.parametrize('calls', [1, 2])
@pytest.mark.parametrize('print_stats', [False, True])
def test_shared_module_counter_is_accumulated_once(calls, print_stats):
    macs, params = get_model_complexity_info(
        SharedLinearModel(calls), (2, 3), backend='pytorch',
        input_constructor=lambda size: torch.ones(1, *size),
        as_strings=False, print_per_layer_stat=print_stats,
        backend_specific_config={'count_functional': False})

    # Each actual call processes two rows through a 3 x 3 weight matrix.
    assert macs == calls * 2 * 3 * 3
    assert params == 3 * 3
