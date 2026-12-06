import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import selection,improvement,confusion_metrics,fingerprint

class ProtocolTests(unittest.TestCase):
    def test_single_task_selection(self):
        m=dict(cls_f1=.1,seg_iou_all=.8,det_ap50=.2)
        self.assertEqual(selection(m,'s'),.8)
        self.assertAlmostEqual(selection(m,'csd'),1.1/3)
    def test_false_foreground_penalized(self):
        self.assertEqual(confusion_metrics([[90,10],[0,10]])['iou'],.5)
    def test_early_stop_small_improvement(self):
        best,ref,stale,save=improvement(.80001,.8,.8,4,.0001)
        self.assertTrue(save);self.assertEqual(stale,5);self.assertEqual(ref,.8)
    def test_fingerprint(self):
        self.assertEqual(fingerprint(dict(a=1,b=2)),fingerprint(dict(b=2,a=1)))
    def test_factorial_controls(self):
        cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/suite.json').read_text())
        arms=[a for a in cfg['runs'] if a['core'] and a['tasks']=='csd']
        self.assertEqual({(a['detail'],a['rmi']) for a in arms},{(False,False),(False,True),(True,False),(True,True)})
    def test_negative_labels_and_scene_overlap(self):
        import numpy as np
        from PIL import Image
        from audit_data import audit
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for i,s in enumerate(['train','val','test']):
                Image.fromarray(np.zeros((256,256,4),dtype=np.uint8)).save(root/(s+'.png'))
                mask=np.zeros((256,256),dtype=np.uint8)
                if i==0:mask[10:20,10:20]=1
                Image.fromarray(mask).save(root/(s+'_mask.png'))
                row=dict(image=str(root/(s+'.png')),mask=str(root/(s+'_mask.png')),class_label=int(i==0),group=s)
                (root/(s+'.json')).write_text(json.dumps([row]))
            with patch('audit_data.require_mnt',return_value=root):
                self.assertTrue(audit(dict(root=folder,dataset='.'))['group_check_complete'])
                Image.fromarray(np.ones((256,256),dtype=np.uint8)).save(root/'val_mask.png')
                with self.assertRaisesRegex(ValueError,'Negative has labels'):audit(dict(root=folder,dataset='.'))
                Image.fromarray(np.zeros((256,256),dtype=np.uint8)).save(root/'val_mask.png')
                p=root/'val.json';row=json.loads(p.read_text());row[0]['group']='train';p.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError,'Group leakage'):audit(dict(root=folder,dataset='.'))

if __name__=='__main__':unittest.main()
