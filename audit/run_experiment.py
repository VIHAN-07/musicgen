"""Run an auditable pitch-token benchmark. Synthetic exercises are NOT musical quality evidence."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from src.models.research_hybrid_model import ResearchHybridMusicModel

VARIANTS = {
    "hybrid": {},
    "lstm": {"architecture": "lstm"},
    "transformer": {"architecture": "transformer"},
    "no_cross": {"use_cross_attention": False},
    "no_phase": {"phase_encoding": False},
    "fixed_fusion": {"adaptive_fusion": False},
}
VOCAB = 128  # literal MIDI pitches, no arbitrary mapping, no rests or duration claims

def synthetic_pieces(seed=20261212, count=60, length=25):
    rng = np.random.default_rng(seed)
    groups = []
    for i in range(count):
        motif = rng.choice(np.arange(48, 80), size=4, replace=False)
        # Distinct motifs, repeated with occasional deterministic shifts; artificial task only.
        notes = np.tile(motif, (length+3)//4)[:length].copy()
        notes[8:16] += rng.choice([-2, 0, 2])
        groups.append({"group": f"synthetic-{i:03d}", "notes": notes.tolist()})
    return groups

def load_pieces(path):
    raw = Path(path).read_bytes()
    pieces = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    return pieces, hashlib.sha256(raw).hexdigest()

def split_pieces(pieces, context, seed=20261212):
    by_group, seen = {}, {}
    for obj in pieces:
        group, notes = str(obj["group"]), obj["notes"]
        if not group or any(type(v) is not int or not 0 <= v < VOCAB for v in notes):
            raise ValueError("require nonempty source group and literal integer MIDI pitches 0..127")
        if len(notes) <= context:
            continue
        key = tuple(notes)
        if key in seen and seen[key] != group:
            raise ValueError("identical sequences assigned to different source groups")
        if key in seen:
            continue
        seen[key] = group
        by_group.setdefault(group, []).append(np.asarray(notes, np.int32))
    ids = sorted(by_group)
    if len(ids) < 10:
        raise ValueError("at least 10 distinct source groups with usable sequences required")
    order = np.random.default_rng(seed).permutation(ids).tolist()
    n = len(order)
    cuts = int(.7*n), int(.85*n)
    split = [order[:cuts[0]], order[cuts[0]:cuts[1]], order[cuts[1]:]]
    # Non-overlapping target blocks inside each piece. Split happens first.
    arrays = [np.stack([seq[j:j+context+1] for g in groups for seq in by_group[g]
                       for j in range(0,len(seq)-context,context)]) for groups in split]
    return arrays, split

def markov_baselines(train, test, validation=None):
    """Tune Laplace smoothing on validation only; periodic-copy is an explicit synthetic-task challenge."""
    unigram_counts = np.bincount(train[:,1:].ravel(),minlength=VOCAB).astype(float)
    counts = np.zeros((VOCAB,VOCAB),dtype=float)
    np.add.at(counts,(train[:,:-1].ravel(),train[:,1:].ravel()),1)
    def losses(name, alpha, data):
        x,y=data[:,:-1],data[:,1:]
        unigram=(unigram_counts+alpha)/(unigram_counts.sum()+alpha*VOCAB)
        if name=="unigram": return -np.log(unigram[y]).mean(axis=1)
        if name=="bigram":
            transition=(counts+alpha)/(counts.sum(axis=1,keepdims=True)+alpha*VOCAB)
            return -np.log(transition[x,y]).mean(axis=1)
        if name=="period4_copy":
            probs=np.broadcast_to(unigram[y],y.shape).copy()
            # Predict token t from t-4 only when that token is in causal context.
            if y.shape[1]>=4:
                probs[:,3:] = alpha*probs[:,3:] + (1-alpha)*(y[:,3:]==data[:,:-4])
            return -np.log(probs).mean(axis=1)
        raise ValueError(name)
    result={"uniform":(np.full(len(test),np.log(VOCAB)),None)}
    for name in ["unigram","bigram","period4_copy"]:
        grid=[.01,.1,.3,.7] if name=="period4_copy" else [.01,.1,1.]
        alpha=min(grid,key=lambda a:float(losses(name,a,validation).mean())) if validation is not None else grid[-1]
        result[name]=(losses(name,alpha,test),alpha)
    return result if validation is not None else {k:v[0] for k,v in result.items()}

def crossentropy(model, batch):
    logits = model(tf.convert_to_tensor(batch[:,:-1]), training=False)
    return tf.keras.losses.sparse_categorical_crossentropy(batch[:,1:], logits, from_logits=True).numpy()

def score(model, data, batch_size):
    return np.concatenate([crossentropy(model,data[i:i+batch_size]).mean(axis=1)
                           for i in range(0,len(data),batch_size)])

def train_variant(name, seed, arrays, args):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = ResearchHybridMusicModel(VOCAB, d_model=args.width, num_layers=2, num_heads=4,
                lstm_units=args.width, dropout_rate=0.0, max_length=args.context, num_styles=0, **VARIANTS[name])
    train,val,test = arrays
    model(train[:1,:-1])
    optimizer = tf.keras.optimizers.Adam(.003, clipnorm=1)
    @tf.function(input_signature=[tf.TensorSpec([None,args.context+1],tf.int32)])
    def step(batch):
        with tf.GradientTape() as tape:
            logits=model(batch[:,:-1],training=True)
            loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(batch[:,1:],logits,from_logits=True))
        gradients=tape.gradient(loss,model.trainable_variables)
        optimizer.apply_gradients(zip(gradients,model.trainable_variables))
        return loss
    rng = np.random.default_rng(seed)
    best = float("inf")
    history = []
    start = time.monotonic()
    for epoch in range(args.epochs):
        permutation = rng.permutation(len(train))
        losses=[]
        for i in range(0,len(train),args.batch):
            batch=train[permutation[i:i+args.batch]]
            losses.append((float(step(batch)),len(batch)))
        validation=float(score(model,val,args.batch).mean())
        history.append({"epoch":epoch+1,"train_nll":sum(l*n for l,n in losses)/len(train),"validation_nll":validation})
        if validation < best:
            best = validation
            weights = model.get_weights()
            best_epoch = epoch+1
    model.set_weights(weights)
    elapsed=time.monotonic()-start
    per_example=score(model,test,args.batch)
    return per_example, {"parameters":model.count_params(),"best_validation_epoch":best_epoch,
                         "history":history,"elapsed_seconds":elapsed}

def main():
    parser=argparse.ArgumentParser()
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic",action="store_true")
    src.add_argument("--pieces",help="JSONL records with source group and literal monophonic MIDI pitch list")
    parser.add_argument("--out",required=True)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--context",type=int,default=24)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--width",type=int,default=32)
    parser.add_argument("--seeds",type=int,nargs="+",default=[17,29,43])
    parser.add_argument("--variants",nargs="+",choices=list(VARIANTS),default=list(VARIANTS))
    parser.add_argument("--gpu",action="store_true")
    args=parser.parse_args()
    if min(args.epochs,args.context,args.batch,args.width)<1 or args.width%4:
        parser.error("positive dimensions and width divisible by four required")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    gpus=tf.config.list_physical_devices("GPU")
    if args.gpu:
        if not gpus: raise RuntimeError("GPU requested but unavailable")
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
    else:
        tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    if args.synthetic:
        pieces=synthetic_pieces(length=args.context+1)
        digest=hashlib.sha256(json.dumps(pieces,sort_keys=True).encode()).hexdigest()
    else:
        pieces,digest=load_pieces(args.pieces)
    arrays,groups=split_pieces(pieces,args.context)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    manifest={"arguments":vars(args),"python":platform.python_version(),"platform":platform.platform(),
              "tensorflow":tf.__version__,"numpy":np.__version__,"device":"GPU" if args.gpu else "CPU",
              "dataset_sha256":digest,"split_groups":groups,"split_windows":list(map(len,arrays)),
              "scope":"synthetic software validation only" if args.synthetic else "user-supplied pitch corpus; verify grouping/licensing externally"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows=[]
    with (out/"per_window.csv").open("w",newline="") as f, (out/"training.jsonl").open("w") as log:
        writer=csv.writer(f);writer.writerow(["variant","seed","test_window","mean_token_nll"])
        def record(name,seed,losses,detail):
            for i,loss in enumerate(losses): writer.writerow([name,seed,i,float(loss)])
            f.flush()
            nll=float(np.mean(losses))
            row={"variant":name,"seed":seed,"test_nll":nll,"perplexity":float(np.exp(nll)),**detail}
            rows.append(row);log.write(json.dumps(row)+"\n");log.flush()
            print(name,seed,round(nll,5),round(float(np.exp(nll)),4),flush=True)
        for name, (losses,alpha) in markov_baselines(arrays[0],arrays[2],arrays[1]).items(): record(name,None,losses,{"validation_selected_alpha":alpha})
        for seed in args.seeds:
            for variant in args.variants:
                losses,detail=train_variant(variant,seed,arrays,args)
                record(variant,seed,losses,detail)
    (out/"summary.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    main()
