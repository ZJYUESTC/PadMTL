"""CPU structural smoke with synthetic data and explicitly random MAE initialization."""
import json,unittest,torch
from pathlib import Path
from padmtl.model import Model
from padmtl.encoder import _inflate
from padmtl.rmi_loss import RMIRegion

class ModelTests(unittest.TestCase):
    def test_nir_initialization(self):
        conv=torch.nn.Conv2d(3,8,4,stride=4)
        new=_inflate(conv)
        self.assertTrue(torch.equal(new.weight[:,3],conv.weight.mean(1)))
        self.assertTrue(torch.equal(new.weight[:,:3],conv.weight))
    def test_rmi_backward(self):
        z=torch.randn(2,2,32,32,requires_grad=True);y=torch.zeros(2,32,32,dtype=torch.long);y[0,5:15,5:15]=1
        loss=RMIRegion()(z,y);self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all());self.assertGreater(z.grad.abs().sum().item(),0)
    def test_full_model_train_and_eval(self):
        torch.set_num_threads(4);torch.manual_seed(7)
        norm=json.loads((Path(__file__).resolve().parents[1]/'configs/normalization.json').read_text())
        model=Model(norm['mean'],norm['std'],pretrained=False)
        images=[torch.rand(4,256,256),torch.rand(4,256,256)]
        targets=[dict(boxes=torch.tensor([[80.,80.,93.,94.]]),labels=torch.ones(1,dtype=torch.long)),dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long))]
        model.train();det,cls,seg,aux=model(images,targets)
        self.assertEqual(tuple(cls.shape),(2,2));self.assertEqual(tuple(seg.shape),(2,2,256,256))
        raw=model.det.backbone.raw;self.assertEqual([tuple(x.shape[-2:]) for x in raw],[(64,64),(32,32),(16,16),(8,8)])
        mask=torch.zeros(2,256,256,dtype=torch.long);mask[0,60:130,60:130]=1
        w=torch.tensor([1.,2.])
        loss=.2*torch.nn.functional.cross_entropy(cls,torch.tensor([1,0]))+.3*(torch.nn.functional.cross_entropy(seg,mask,weight=w)+.4*torch.nn.functional.cross_entropy(aux,mask,weight=w)+RMIRegion()(seg,mask))+.5*sum(det.values())
        self.assertTrue(torch.isfinite(loss));loss.backward()
        grad=model.det.backbone.encoder.net.patch_embed.proj.weight.grad
        self.assertIsNotNone(grad);self.assertTrue(torch.isfinite(grad).all());self.assertGreater(grad.abs().sum().item(),0)
        model.zero_grad(set_to_none=True);model.eval()
        with torch.inference_mode():pred,cl,sg,_=model(images[:1])
        self.assertEqual(tuple(sg.shape),(1,2,256,256));self.assertEqual(tuple(cl.shape),(1,2))
        self.assertEqual(pred[0]['boxes'].shape[-1],4)
        self.assertTrue(all(x==1 for x in pred[0]['labels'].tolist()))
if __name__=='__main__':unittest.main()
