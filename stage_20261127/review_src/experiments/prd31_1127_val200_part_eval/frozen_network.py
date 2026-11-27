# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Frozen part-localization network construction."""

def build(torch, pretrained=None):
    """Implement the build operation in this experiment.

    Args:
        torch: Input to the operation; see its use in the implementation. Accesses: .nn, .tensor, .cat.
        pretrained: Input to the operation; see its use in the implementation.

    Returns:
        result of Net. See the branches below for exact values."""
    from torchvision.models import resnet18
    nn = torch.nn
    f = nn.functional

    def block(c, o):
        """Implement the block operation in this experiment.

        Args:
            c: Input to the operation; see its use in the implementation.
            o: Input to the operation; see its use in the implementation.

        Returns:
            result of nn.Sequential. See the branches below for exact values."""
        return nn.Sequential(nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Net(nn.Module):
        """Net encapsulates the state and operations for this experiment.

        Public methods: forward.
        Base classes: nn.Module."""

        def __init__(self):
            super().__init__()
            self.encoder = resnet18(weights=None)
            if pretrained is not None:
                self.encoder.load_state_dict(pretrained, strict=True)
            del self.encoder.layer4, self.encoder.fc, self.encoder.avgpool
            self.raw = block(4, 16)
            self.up2 = block(256 + 128, 96)
            self.up1 = block(96 + 64, 64)
            self.up0 = block(64 + 64, 32)
            self.full = block(32 + 16, 24)
            self.out = nn.Conv2d(24, 19, 1)
            self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
            self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

        def forward(self, x):
            """Compute the model forward pass for the supplied input tensors.

            Args:
                x: Input to the operation; see its use in the implementation.

            Returns:
                result of self.out. See the branches below for exact values."""
            e = self.encoder
            raw = self.raw(x)
            s = e.relu(e.bn1(e.conv1((x[:, :3] - self.mean) / self.std)))
            l = e.layer1(e.maxpool(s))
            m = e.layer2(l)
            h = e.layer3(m)

            def merge(v, skip, block):
                """Implement the merge operation in this experiment.

                Args:
                    v: Input to the operation; see its use in the implementation.
                    skip: Input to the operation; see its use in the implementation. Accesses: .shape.
                    block: Input to the operation; see its use in the implementation.

                Returns:
                    result of block. See the branches below for exact values."""
                return block(torch.cat((f.interpolate(v, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip), dim=1))
            return self.out(merge(merge(merge(merge(h, m, self.up2), l, self.up1), s, self.up0), raw, self.full))
    return Net()

# Original comments (line numbers refer to the frozen source):
# Original L1: Exact V66.4 architecture function, K=19. No weight download.
