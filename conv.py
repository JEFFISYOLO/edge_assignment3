import io, pickle, os, numpy as np, pandas as pd
from PIL import Image
base="https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/"
out="data/cifar-10-batches-py"; os.makedirs(out,exist_ok=True)
def load(f):
    df=pd.read_parquet(base+f)
    ic=[c for c in df.columns if 'im' in c][0]; lc=[c for c in df.columns if 'label' in c][0]
    X=np.stack([np.array(Image.open(io.BytesIO(d['bytes'])).convert('RGB')) for d in df[ic]])
    return X.transpose(0,3,1,2).reshape(len(X),-1).astype(np.uint8), df[lc].tolist()
def dump(name,X,y):
    pickle.dump({"data":X,"labels":y,"batch_label":name,"filenames":[]},open(f"{out}/{name}","wb"))
X,y=load("train-00000-of-00001.parquet")
for i in range(5): dump(f"data_batch_{i+1}",X[i*10000:(i+1)*10000],y[i*10000:(i+1)*10000])
X,y=load("test-00000-of-00001.parquet"); dump("test_batch",X,y)
pickle.dump({'label_names':['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']},open(f"{out}/batches.meta","wb"))
print("ok")
