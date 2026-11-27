# Exact V66.4 architecture function, K=19. No weight download.
def build(torch, pretrained=None):
    from torchvision.models import resnet18
    nn=torch.nn; f=nn.functional
    def block(c,o):
        return nn.Sequential(nn.Conv2d(c,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(inplace=True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(inplace=True))
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.encoder=resnet18(weights=None)
            if pretrained is not None: self.encoder.load_state_dict(pretrained,strict=True)
            del self.encoder.layer4, self.encoder.fc, self.encoder.avgpool
            self.raw=block(4,16); self.up2=block(256+128,96); self.up1=block(96+64,64); self.up0=block(64+64,32); self.full=block(32+16,24); self.out=nn.Conv2d(24,19,1)
            self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]); self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])
        def forward(self,x):
            e=self.encoder; raw=self.raw(x); s=e.relu(e.bn1(e.conv1((x[:,:3]-self.mean)/self.std))); l=e.layer1(e.maxpool(s)); m=e.layer2(l); h=e.layer3(m)
            def merge(v,skip,block):return block(torch.cat((f.interpolate(v,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip),dim=1))
            return self.out(merge(merge(merge(merge(h,m,self.up2),l,self.up1),s,self.up0),raw,self.full))
    return Net()
