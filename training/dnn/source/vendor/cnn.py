"""CNN using exactly the RNN sequence/context inputs; no summary-feature branch."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common import OWN_CONTEXT_WIDTH,CNN_ARCHITECTURE_VERSION

ARCHITECTURE_VERSION = CNN_ARCHITECTURE_VERSION


def chronological_month_pad(x, radius=1):
    """Connect December to next January, with zeros only at global endpoints."""
    if x.ndim != 4 or x.shape[-1] != 12:
        raise ValueError('Expected batch, channels, original years, 12 months')
    if not 0 <= radius <= 12:
        raise ValueError('Month halo radius must be between 0 and 12')
    if radius == 0:
        return x
    return F.pad(x.flatten(2), (radius, radius)).unfold(2, 12 + 2 * radius, 12)


class ClimateCNN(nn.Module):
    def __init__(self, climate_channels=13, flat_width=292):
        super().__init__()
        self.climate_channels = climate_channels
        self.stem = nn.Sequential(nn.Conv2d(climate_channels, 16, 1), nn.SiLU())
        self.month_conv = nn.Sequential(nn.Conv2d(16, 24, (3, 3), padding=(1, 0)), nn.SiLU())
        self.avg_pool = nn.AvgPool2d((4, 1))
        self.max_pool = nn.MaxPool2d((4, 1))
        self.year_conv = nn.Sequential(nn.Conv2d(48, 32, (3, 1), padding=(1, 0)), nn.SiLU())
        self.context_net = nn.Sequential(nn.Linear(OWN_CONTEXT_WIDTH, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32 * 2 * 12 + 32, 64), nn.SiLU(), nn.Linear(64, 2))
        self.float()

    def architecture_spec(self):
        return dict(version=ARCHITECTURE_VERSION, climate_channels=self.climate_channels,
                    context_width=OWN_CONTEXT_WIDTH, flat_features_used=0,
                    calendar_shapes=[[40, 12], [10, 12], [1, 12]],
                    month_padding='true previous/next year; global ends zero',
                    pooling='parallel average/max over years; all 12 months retained',
                    parameters=sum(p.numel() for p in self.parameters()), dtype='float32')

    def forward_features(self, sequence):
        if sequence.ndim == 3 and tuple(sequence.shape[1:]) == (40, 12 * self.climate_channels):
            sequence = sequence.reshape(len(sequence), 40, 12, self.climate_channels)
        if sequence.ndim != 4 or tuple(sequence.shape[1:]) != (40, 12, self.climate_channels):
            raise ValueError('CNN requires (batch,40,12,channels) or RNN-compatible (batch,40,12*channels)')
        x = sequence.permute(0, 3, 1, 2).contiguous()
        x = self.month_conv(chronological_month_pad(self.stem(x)))
        x = self.year_conv(torch.cat((self.avg_pool(x), self.max_pool(x)), dim=1))
        return torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1)

    def forward(self, sequence, context, flat=None):
        climate = self.forward_features(sequence).flatten(1)
        return self.head(torch.cat((climate, self.context_net(context)), dim=1))


# Keep the shared factory entry point; old v2 weights are intentionally incompatible.
CalendarCNN = ClimateCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'fit'), nargs='?', default='plan')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.json'))
    parser.add_argument('--job-stage', choices=('baseline', 'pseudo'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.command == 'plan':
        cfg = json.loads(args.config.read_text(encoding='utf-8'))
        model = CalendarCNN(cfg['climate_channels'], 19 * cfg['climate_channels'] + OWN_CONTEXT_WIDTH)
        print(json.dumps(dict(architecture=model.architecture_spec(), training_started=False,
                             epochs_per_stage=cfg['neural_epochs'], output_root=cfg['output_root']), indent=2))
        return
    if not args.execute or args.job_stage is None:
        parser.error('fit requires --execute and --job-stage; no training started')
    from pipeline import main as pipeline_main
    sys.argv = [str(Path(__file__).with_name('pipeline.py')), 'fit', '--model', 'cnn',
                '--config', str(args.config), '--job-stage', args.job_stage, '--execute']
    pipeline_main()


if __name__ == '__main__':
    main()
