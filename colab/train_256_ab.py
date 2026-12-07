"""Matched 256-pixel reconstruction and adversarial fine-tuning from epoch 48."""
import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(4, out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(4, out_channels), nn.ReLU(),
    )

class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(4, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.center = block(64, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = block(32, 16)
        self.output = nn.Conv2d(16, 3, 1)

    def forward(self, inputs):
        a = self.enc1(inputs)
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        middle = self.center(self.pool(c))
        v = self.dec3(torch.cat((self.up3(middle), c), dim=1))
        v = self.dec2(torch.cat((self.up2(v), b), dim=1))
        v = self.dec1(torch.cat((self.up1(v), a), dim=1))
        return torch.sigmoid(self.output(v))


def training_sample(row, images, rng):
    a = images[row['sha1']]
    h, w = a.shape[:2]
    left = int(rng.integers(w - 256 + 1))
    top = int(rng.integers(h - 256 + 1))
    crop = a[top:top+256, left:left+256]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    side = int(rng.choice((32,64)))
    x, y = rng.integers(0, 257-side, size=2)
    return crop, x, y, side

def batch(samples, device):
    target = torch.from_numpy(np.stack([s[0] for s in samples])).permute(0,3,1,2).to(device).float()/255
    mask_array = np.zeros((len(samples),1,256,256), dtype=bool)
    for i, (_,x,y,side) in enumerate(samples):
        mask_array[i,:,y:y+side,x:x+side] = True
    mask = torch.from_numpy(mask_array).to(device)
    hidden = target.masked_fill(mask,0)
    return torch.cat((hidden,mask.float()),1).contiguous(memory_format=torch.channels_last), mask, target


class LocalDiscriminator(nn.Sequential):
    """Score local patches, conditioned on the location of the generated pixels."""
    def __init__(self):
        super().__init__(
            nn.Conv2d(4, 16, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, 3, padding=1),
        )


def local_patches(rgb, mask, samples):
    joined = torch.cat((rgb, mask.float()), 1)
    patches = []
    for i, (_, x, y, side) in enumerate(samples):
        width = side + 32
        left = int(np.clip(x - 16, 0, 256 - width))
        top = int(np.clip(y - 16, 0, 256 - width))
        crop = joined[i:i+1, :, top:top+width, left:left+width]
        patches.append(F.interpolate(crop, size=(64, 64), mode='area'))
    return torch.cat(patches)


def step(model, opt, samples, device, disc=None, disc_opt=None):
    inputs, mask, truth = batch(samples, device)
    pred = model(inputs)
    per_image = ((pred-truth).abs()*mask).sum((1,2,3)) / (3*mask.sum((1,2,3)))
    loss = per_image.mean()
    diagnostics = {}
    if disc is not None:
        completed = torch.where(mask, pred, inputs[:,:3])
        fake = local_patches(completed, mask, samples)
        real = local_patches(truth, mask, samples)
        disc.requires_grad_(True)
        disc_opt.zero_grad(set_to_none=True)
        d_loss = (F.softplus(-disc(real)).mean() + F.softplus(disc(fake.detach())).mean()) / 2
        d_loss.backward()
        disc_opt.step()
        disc.requires_grad_(False)
        adv = F.softplus(-disc(fake)).mean()
        loss = loss + 0.01*adv
        diagnostics = {'disc_loss':d_loss.item(), 'generator_adv_loss':adv.item()}
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return {'train_mae':per_image.detach().mean().item()*255, **diagnostics}


def read_inputs(bundle):
    with zipfile.ZipFile(bundle) as z:
        meta = json.loads(z.read('metadata.json'))
        images = {r['sha1']:np.array(Image.open(io.BytesIO(z.read(r['sha1']+'.png'))).convert('RGB'))
                  for r in meta['images']}
        start_bytes = z.read('epoch48.pt')
        example_ids = json.loads(z.read('example_ids.json'))
    train = [r for r in meta['images'] if r['split']=='train']
    val = {r['sha1'] for r in meta['images'] if r['split']=='val'}
    cases = meta['validation']
    assert len(train)==290 and len(images)==351 and len(val)==61 and len(cases)==610
    assert val=={r['sha1'] for r in cases} and all(r['split']=='val' for r in cases)
    return images, train, cases, start_bytes, example_ids


def validation_sample(row, images):
    return images[row['sha1']], int(row['x']), int(row['y']), int(row['side'])


@torch.inference_mode()
def evaluate(model, cases, images, device):
    model.eval()
    scores = []
    for start in range(0,len(cases),8):
        chunk = cases[start:start+8]
        inputs,mask,target = batch([validation_sample(r,images) for r in chunk],device)
        completed = torch.where(mask, model(inputs), inputs[:,:3])
        delta = completed.mul(255).round() - target.mul(255).round()
        if (delta*~mask).abs().max().item() != 0:
            raise RuntimeError('Observed pixels changed')
        count = 3*mask.sum((1,2,3))
        metrics = torch.stack((delta.abs().sum((1,2,3))/count,delta.square().sum((1,2,3))/count),1)
        for row,(mae,mse) in zip(chunk,metrics.tolist()):
            info = {k:row[k] for k in ('sha1','file','city','split','side','number','x','y')}
            scores.append(dict(**info, unet_mae=mae, unet_mse=mse,
                               telea_mae=float(row['mae']), telea_mse=float(row['mse'])))
    metrics = ('unet_mae','unet_mse','telea_mae','telea_mse')
    groups = defaultdict(list)
    for r in scores:
        groups[int(r['side']),r['city']].append(r)
    city = [dict(side=s,city=c,**{m:mean(r[m] for r in g) for m in metrics})
            for (s,c),g in sorted(groups.items())]
    macro = [dict(side=s,**{m:mean(r[m] for r in city if r['side']==s) for m in metrics})
             for s in (32,64)]
    return scores,city,macro


def write_rows(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)


def save_scores(folder, evaluation):
    for name, rows in zip(('validation_scores.csv','by_city.csv','comparison.csv'),evaluation):
        write_rows(folder/name,rows)


@torch.inference_mode()
def examples(model, cases, images, example_ids, device, path):
    model.eval()
    city_names={'上海':'Shanghai','香港':'Hong Kong','曼哈顿':'Manhattan'}
    sheet=Image.new('RGB',(4*208,len(example_ids)*238),'white')
    draw=ImageDraw.Draw(sheet)
    for i,idx in enumerate(example_ids):
        row=cases[idx]
        sample=validation_sample(row,images)
        original,x,y,s=sample
        inp,mask,_=batch([sample],device)
        pred=torch.where(mask,model(inp),inp[:,:3])
        filled=pred[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
        hidden=original.copy()
        hidden[y:y+s,x:x+s]=0
        telea=cv2.inpaint(hidden,mask[0,0].byte().cpu().numpy()*255,3,cv2.INPAINT_TELEA)
        left,top=min(max(0,x+s//2-64),128),min(max(0,y+s//2-64),128)
        for j,(pixels,title) in enumerate(zip((hidden,telea,filled,original),('Masked','Telea','U-Net','Original'))):
            detail=Image.fromarray(pixels[top:top+128,left:left+128]).resize((200,200))
            draw.text((j*208+3,i*238+3),f"{city_names[row['city']]} / {s}px / {title}",fill='black')
            sheet.paste(detail,(j*208,i*238+22))
    sheet.save(path)


def run(bundle, output_root, variant):
    if variant not in ('A','B') or not torch.cuda.is_available():
        raise RuntimeError('请选择 Colab GPU 运行 A 或 B 实验。')
    device=torch.device('cuda')
    seed=42
    torch.manual_seed(seed)
    images,train,cases,start_bytes,example_ids=read_inputs(bundle)
    rng=np.random.default_rng(seed)
    for _ in range(48):
        for i in rng.permutation(len(train)):
            training_sample(train[i],images,rng)
    model=SmallUNet().to(device,memory_format=torch.channels_last)
    initial=torch.load(io.BytesIO(start_bytes),map_location=device,weights_only=True)
    assert initial['epoch']==48
    model.load_state_dict(initial['state_dict'])
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    disc=LocalDiscriminator().to(device) if variant=='B' else None
    disc_opt=torch.optim.Adam(disc.parameters(),lr=1e-4) if disc is not None else None
    out=Path(output_root)/('unet256_'+variant+'_result')
    candidate=out/'best_new'
    candidate.mkdir(parents=True,exist_ok=True)
    evaluation=evaluate(model,cases,images,device)
    start_score=mean(r['unet_mae'] for r in evaluation[2])
    if abs(start_score-20.2121048)>0.01:
        raise RuntimeError(f'第 48 轮权重或验证成绩不匹配：{start_score}')
    print(f'{variant} · 起点第 48 轮 · 验证 MAE {start_score:.4f}',flush=True)
    best_epoch,best=48,start_score
    new_best=float('inf')
    history=[]
    (out/'best.pt').write_bytes(start_bytes)
    save_scores(out,evaluation)
    for epoch in range(49,69):
        model.train()
        totals=defaultdict(float)
        order=rng.permutation(len(train))
        for start in range(0,len(order),8):
            indices=order[start:start+8]
            samples=[training_sample(train[i],images,rng) for i in indices]
            for k,v in step(model,opt,samples,device,disc,disc_opt).items():
                totals[k]+=v*len(indices)
        evaluation=evaluate(model,cases,images,device)
        small,large=[r['unet_mae'] for r in evaluation[2]]
        criterion=(small+large)/2
        history.append(dict(epoch=epoch,**{k:v/len(train) for k,v in totals.items()},
                            val_mae32=small,val_mae64=large,selection_mae=criterion))
        write_rows(out/'history.csv',history)
        if criterion<new_best:
            new_best,new_epoch=criterion,epoch
            torch.save(dict(epoch=epoch,seed=seed,state_dict=model.state_dict()),candidate/'best.pt')
            save_scores(candidate,evaluation)
        if criterion<best:
            best,best_epoch=criterion,epoch
            shutil.copyfile(candidate/'best.pt',out/'best.pt')
            save_scores(out,evaluation)
        print(f'Epoch {epoch}/68 | 32px {small:.3f} | 64px {large:.3f} | best {best_epoch} ({best:.3f})',flush=True)
        if epoch-best_epoch>=8:
            break
    for folder in (out,candidate):
        model.load_state_dict(torch.load(folder/'best.pt',map_location=device,weights_only=True)['state_dict'])
        examples(model,cases,images,example_ids,device,folder/'examples.png')
    info=dict(variant=variant,device=torch.cuda.get_device_name(),pytorch=str(torch.__version__),
              seed=seed,start_epoch=48,start_mae=start_score,start_weight_sha256=hashlib.sha256(start_bytes).hexdigest(),
              last_epoch=epoch,best_epoch=best_epoch,best_mae=best,best_new_epoch=new_epoch,best_new_mae=new_best,
              epochs_run=len(history),patience=8,max_extra_epochs=20,optimizer='fresh Adam',lr=1e-4,batch_size=8,
              adversarial_weight=0.01 if disc is not None else 0,disc_lr=1e-4 if disc is not None else None,
              validation_photos=61,validation_holes=len(cases),example_indices=example_ids)
    (out/'run.json').write_text(json.dumps(info,indent=2))
    names=['best.pt','comparison.csv','by_city.csv','validation_scores.csv','examples.png']
    result=out.with_suffix('.zip')
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names+['best_new/'+name for name in names]+['history.csv','run.json']:
            z.write(out/name,name)
    print(f'{variant} · best epoch {best_epoch} · selection MAE {best:.4f} · best new epoch {new_epoch} ({new_best:.4f})')
    return result
