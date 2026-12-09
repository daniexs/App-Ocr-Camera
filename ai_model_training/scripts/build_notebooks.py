"""Build the single end-to-end Donut Colab notebook."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def py(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip().splitlines(keepends=True)}


def main() -> None:
    cells = [
        md("""# KTP Indonesia: image-to-JSON dengan Donut

Satu runtime Colab, satu notebook. Jalankan dari atas ke bawah. Default `QUICK_TEST` hanya mengambil sejumlah kecil row `flat`; `FULL_TRAIN` harus dipilih dengan sengaja dan melewati pemeriksaan ukuran/storage. Training baru berjalan setelah audit contoh, gambar, bounding box, target JSON, dan split berhasil. Donut memproses gambar langsung tanpa OCR eksternal.

Data: [cloverx-id/indonesian-id-card-dummy](https://huggingface.co/datasets/cloverx-id/indonesian-id-card-dummy), revision `872d9996ef00c205457b5745e74ca74646eb017f`, CC BY 4.0. Model dasar: [naver-clova-ix/donut-base](https://huggingface.co/naver-clova-ix/donut-base), MIT. Dataset card/viewer sebelumnya memperlihatkan `flat` 24.000 PNG dan `augmented` 108.804 JPEG; audit isi lengkap belum dilakukan."""),
        py('''# Pilihan workflow — ubah hanya konfigurasi ini.
RUN_MODE = "QUICK_TEST"  # QUICK_TEST | FULL_TRAIN | EXPORT_ONLY
DATA_CONFIG = "flat"    # augmented disiapkan hanya setelah baseline flat
QUICK_ROWS = 64
QUICK_EPOCHS = 1
FULL_EPOCHS = 12
TRAIN_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
LEARNING_RATE = 3e-5
MAX_TARGET_TOKENS = 512
IMAGE_SIZE = (1280, 960) # (height, width); model processor dapat menetapkan ukuran
SEED = 42
DATASET_REPO = "cloverx-id/indonesian-id-card-dummy"
DATASET_REVISION = "872d9996ef00c205457b5745e74ca74646eb017f"
MODEL_ID = "naver-clova-ix/donut-base"
FULL_FLAT_PARQUET_BYTES = 12_450_147_842
'''),
        md("## 1. Source, dependensi, GPU, Drive, dan preflight"),
        py('''from pathlib import Path
import os, sys, subprocess, json, shutil, hashlib, random, re, time

repo_root = Path("/content/ktp-repo")
if not (repo_root / "ai_model_training").is_dir():
    repo_url = input("HTTPS URL repository GitHub (tanpa token): ").strip()
    if not repo_url.startswith("https://github.com/"):
        raise ValueError("Masukkan URL HTTPS GitHub tanpa credential.")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "aiDev", repo_url, str(repo_root)], check=True)
project_root = repo_root / "ai_model_training"
os.chdir(project_root)
subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements-colab.txt"], check=True)
# SentencePiece 0.2.3 bundles protobuf code generated for runtime 7.36.1,
# while some Colab images still ship protobuf 6.x. Pin 0.2.2 and verify now.
import importlib.metadata as package_metadata
print("SentencePiece:", package_metadata.version("sentencepiece"))
import sentencepiece.sentencepiece_model_pb2
import google.protobuf
print("Protobuf runtime:", google.protobuf.__version__)
if package_metadata.version("sentencepiece") != "0.2.2":
    raise RuntimeError("Versi SentencePiece tidak sesuai. Restart runtime Colab, lalu jalankan notebook dari awal.")
import torch
if not torch.cuda.is_available():
    raise RuntimeError("GPU CUDA tidak tersedia. Pilih Colab GPU sebelum melanjutkan.")
print("PyTorch", torch.__version__, "GPU", torch.cuda.get_device_name(0))

from google.colab import drive
drive.mount("/content/drive")
drive_root = Path("/content/drive/MyDrive/ktp-ai-output")
dirs = {name: drive_root / name for name in ["model", "processor", "schema", "evaluation", "android", "reports", "checkpoints", "logs", "cache"]}
for p in dirs.values(): p.mkdir(parents=True, exist_ok=True)
work_dir = Path("/content/ktp_ai_work")
work_dir.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(work_dir).free
print(f"Colab local free: {free / 2**30:.1f} GiB; Drive output: {drive_root}")
if RUN_MODE not in {"QUICK_TEST", "FULL_TRAIN", "EXPORT_ONLY"}: raise ValueError("RUN_MODE tidak dikenal")
'''),
        md("## 2. Audit subset flat tanpa full download"),
        py('''from datasets import load_dataset
from PIL import Image, ImageDraw
from IPython.display import display
import pandas as pd

if RUN_MODE == "EXPORT_ONLY":
    print("Lewati dataset dan training; checkpoint yang dipilih akan diekspor pada tahap akhir.")
else:
    rows_to_load = QUICK_ROWS if RUN_MODE == "QUICK_TEST" else 24_000
    required = FULL_FLAT_PARQUET_BYTES * 2 + 8 * 2**30 if RUN_MODE == "FULL_TRAIN" else 2 * 2**30
    print(f"Rencana: config={DATA_CONFIG}, rows={rows_to_load}, konservatif storage lokal >= {required/2**30:.1f} GiB")
    if RUN_MODE == "FULL_TRAIN" and DATA_CONFIG == "flat" and free < required:
        raise RuntimeError("Ruang lokal tidak cukup untuk full flat + cache/processing. Tambah storage / pilih QUICK_TEST.")
    if RUN_MODE == "FULL_TRAIN" and DATA_CONFIG != "flat":
        raise RuntimeError("Workflow full saat ini hanya memvalidasi flat. Augmented ditunda sampai flat baseline lolos.")
    if RUN_MODE == "QUICK_TEST":
        # Dataset Viewer endpoint memberi metadata row terpilih; hanya gambar sampel yang diunduh.
        from src.hf_subset import fetch_rows, download_preview_images
        from huggingface_hub import HfApi
        current_revision = HfApi().dataset_info(DATASET_REPO).sha
        if current_revision != DATASET_REVISION:
            raise RuntimeError(f"Dataset Viewer rows endpoint tidak menerima revision pin. Main sekarang {current_revision}; ekspektasi {DATASET_REVISION}. Quick preview dihentikan agar tidak membaca revisi berbeda.")
        raw_rows, declared_count = fetch_rows(QUICK_ROWS)
        preview_dir = work_dir / "preview_images"
        paths = download_preview_images(raw_rows, preview_dir, max_total_bytes=256*2**20, max_image_bytes=16*2**20)
        for row, path in zip(raw_rows, paths): row["image"] = Image.open(path).convert("RGB")
        from datasets import Dataset
        dataset = Dataset.from_list(raw_rows)
    else:
        # Cache/restart dataset-builder ditaruh di Drive; download hanya terjadi pada FULL_TRAIN.
        dataset = load_dataset(DATASET_REPO, DATA_CONFIG, split="train", revision=DATASET_REVISION,
                               cache_dir=str(dirs["cache"]), trust_remote_code=False)
        declared_count = len(dataset)
    print("Dataset rows:", len(dataset), "declared:", declared_count)
    print("Columns:", dataset.column_names)
    print("Features:", dataset.features)
'''),
        md("## 3. Verifikasi anotasi aktual, konversi target JSON, gambar, dan bbox"),
        py('''from src.hf_subset import parse_annotations, bbox_xyxy

SCHEMA = {
 "provinsi":"provinsi", "kabupaten_kota":"kabupaten_kota", "nik":"nik", "nama":"nama",
 "tempat_lahir":"tempat_lahir", "tanggal_lahir":"tanggal_lahir", "jenis_kelamin":"jenis_kelamin",
 "golongan_darah":"golongan_darah", "alamat":"alamat", "rt_rw":"rt_rw",
 "kelurahan_desa":"kelurahan_desa", "kecamatan":"kecamatan", "agama":"agama",
 "status_perkawinan":"status_perkawinan", "pekerjaan":"pekerjaan",
 "kewarganegaraan":"kewarganegaraan", "berlaku_hingga":"berlaku_hingga"
}
FIELD_ALIASES = {
 # Observed keys in annotations_json.text_fields from the flat config.
 "provinsi":["provinsi","provinsi_header"],
 "kabupaten_kota":["kabupaten_kota","kabupaten/kota","kota_header"],
 "nik":["nik","nik_value"], "nama":["nama","nama_value"],
 "tempat_tanggal_lahir":["tempat_tanggal_lahir","tempat tanggal lahir","ttl_value"],
 "jenis_kelamin":["jenis_kelamin","jenis kelamin","gender_value"],
 "golongan_darah":["golongan_darah","golongan darah","goldarah_value"],
 "alamat":["alamat","alamat_value"], "rt_rw":["rt_rw","rt/rw","rt_rw_value"],
 "kelurahan_desa":["kelurahan_desa","kel/desa","kelurahan/desa","kel_desa_value"],
 "kecamatan":["kecamatan","kecamatan_value"], "agama":["agama","agama_value"],
 "status_perkawinan":["status_perkawinan","status perkawinan","status_value"],
 "pekerjaan":["pekerjaan","pekerjaan_value"], "kewarganegaraan":["kewarganegaraan","wni_value"],
 "berlaku_hingga":["berlaku_hingga","berlaku hingga","berlaku_value"]
}
def canonical_key(value): return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
CANONICAL_ALIASES = {canonical_key(alias) for aliases in FIELD_ALIASES.values() for alias in aliases}
DATE_RE = re.compile(r"(?:\\d{1,2}[-/ ](?:0?1|0?2|0?3|0?4|0?5|0?6|0?7|0?8|0?9|10|11|12)[-/ ]\\d{4}|\\d{1,2}[-/]\\d{1,2}[-/]\\d{4})", re.I)

def row_to_json(row):
    ann = parse_annotations(row)
    by_key = {canonical_key(k): v["text"] for k,v in ann.items()}
    out = {key: None for key in SCHEMA}
    for target, aliases in FIELD_ALIASES.items():
        if target == "tempat_tanggal_lahir":
            continue
        for alias in aliases:
            alias = canonical_key(alias)
            if alias in by_key:
                out[target] = by_key[alias]; break
    # Header annotations include their printed prefix; normalize only those known labels.
    if out["provinsi"]:
        out["provinsi"] = re.sub(r"^PROVINSI\\s+", "", out["provinsi"], flags=re.I).strip() or None
    if out["kabupaten_kota"]:
        out["kabupaten_kota"] = re.sub(r"^(KABUPATEN|KOTA)\\s+", "", out["kabupaten_kota"], flags=re.I).strip() or None
    combined = None
    # Place/date are split only when a date pattern is explicitly present.
    combined = next((by_key[a] for a in FIELD_ALIASES["tempat_tanggal_lahir"] if a in by_key), None)
    if combined:
        match = DATE_RE.search(combined)
        if match:
            date = match.group(0).strip()
            place = combined[:match.start()].strip(" ,-/")
            out["tempat_lahir"] = out["tempat_lahir"] or place or None
            out["tanggal_lahir"] = out["tanggal_lahir"] or date
    # Keep identifiers/text as strings; never infer absent fields.
    return out, ann

if RUN_MODE != "EXPORT_ONLY":
    examples, bbox_errors, unmapped = [], [], {}
    mapped_annotation_count = 0
    for i in range(min(len(dataset), rows_to_load)):
        row = dataset[i]
        target, annotations = row_to_json(row)
        for key, item in annotations.items():
            if not item["valid_bbox"]: bbox_errors.append((i,key,item["bbox"]))
            if canonical_key(key) in CANONICAL_ALIASES:
                mapped_annotation_count += 1
            else:
                unmapped[key] = unmapped.get(key, 0) + 1
        examples.append((i, target, annotations))
    if not examples: raise RuntimeError("Subset kosong")
    print("Sample keys/types:", {k:type(v).__name__ for k,v in dataset[0].items() if k != "image"})
    print("Annotation fields:", list(examples[0][2]))
    print("Invalid bounding boxes:", len(bbox_errors), "unmapped semantic keys:", unmapped)
    if bbox_errors: raise RuntimeError("Ada bbox invalid; hentikan sebelum training.")
    if mapped_annotation_count == 0: raise RuntimeError("Tidak ada semantic annotation yang terpetakan ke JSON. Perbaiki mapping setelah inspeksi; training dihentikan.")
    for i, target, ann in examples[:3]:
        row = dataset[i]; image = row["image"]
        if not isinstance(image, Image.Image): image = Image.open(image).convert("RGB")
        preview = image.copy(); draw=ImageDraw.Draw(preview)
        for item in ann.values():
            x1,y1,x2,y2=item["bbox"]; draw.rectangle((x1,y1,x2,y2), outline="red", width=2)
        display(preview)
        print("Target JSON:\\n", json.dumps(target, ensure_ascii=False, indent=2))
    schema_path=dirs["schema"] / "ktp.schema.json"
    schema_path.write_text(json.dumps({"type":"object","required":list(SCHEMA),"properties":{k:{"type":["string","null"]} for k in SCHEMA}},ensure_ascii=False,indent=2))
    dirs["reports"].joinpath("inspection.json").write_text(json.dumps({"repo":DATASET_REPO,"revision":DATASET_REVISION,"config":DATA_CONFIG,"rows_inspected":len(examples),"invalid_bbox_count":len(bbox_errors),"unmapped_semantic_keys":unmapped,"schema":list(SCHEMA)},ensure_ascii=False,indent=2))
    if len(examples) < min(8, rows_to_load): raise RuntimeError("Jumlah record tervalidasi terlalu sedikit")
'''),
        md("## 4. Identitas dokumen, split leakage-safe, dan target Donut"),
        py('''if RUN_MODE != "EXPORT_ONLY":
    # Group by image hash; where available also group by exact NIK. Never log NIK values.
    from collections import defaultdict
    groups=defaultdict(list)
    for i, target, ann in examples:
        row=dataset[i]; image=row["image"]
        if isinstance(image, Image.Image):
            import io
            buf=io.BytesIO(); image.save(buf,format="PNG"); digest=hashlib.sha256(buf.getvalue()).hexdigest()
        else: digest=hashlib.sha256(Path(image).read_bytes()).hexdigest()
        identity="nik:"+str(target["nik"]) if target.get("nik") else "img:"+digest
        groups[identity].append(i)
    unique_ids=list(groups); random.Random(SEED).shuffle(unique_ids)
    if len(unique_ids)<3: raise RuntimeError("Kurang dari 3 unique document groups untuk leakage-safe split")
    n=len(unique_ids); train_ids=set(unique_ids[:max(1,int(n*.8))]); val_ids=set(unique_ids[max(1,int(n*.8)):max(2,int(n*.9))]); test_ids=set(unique_ids)-train_ids-val_ids
    id_split={g:("train" if g in train_ids else "validation" if g in val_ids else "test") for g in unique_ids}
    records=[]
    for group, indices in groups.items():
        for i in indices:
            target, _=row_to_json(dataset[i])
            records.append({"index":i,"target":target,"split":id_split[group]})
    overlap=set(train_ids)&set(val_ids) | set(train_ids)&set(test_ids) | set(val_ids)&set(test_ids)
    if overlap: raise RuntimeError("Document leakage terdeteksi antar split")
    from transformers import DonutProcessor
    processor=DonutProcessor.from_pretrained(MODEL_ID)
    processor.image_processor.size={"height":IMAGE_SIZE[0],"width":IMAGE_SIZE[1]}
    task_token="<s_ktp>"
    if task_token not in processor.tokenizer.get_vocab(): processor.tokenizer.add_special_tokens({"additional_special_tokens":[task_token]})
    model=None
    train_records=[r for r in records if r["split"]=="train"]
    val_records=[r for r in records if r["split"]=="validation"]
    test_records=[r for r in records if r["split"]=="test"]
    if not train_records or not val_records or not test_records: raise RuntimeError("Split train/validation/test kosong")
    print("Split records:",len(train_records),len(val_records),len(test_records))
'''),
        md("## 5. Fine-tuning Donut, resume, validasi, early stopping"),
        py('''if RUN_MODE != "EXPORT_ONLY":
    from torch.utils.data import Dataset as TorchDataset, DataLoader
    from transformers import VisionEncoderDecoderModel, get_linear_schedule_with_warmup
    from torch.optim import AdamW
    from PIL import Image
    class KTPDonutDataset(TorchDataset):
        def __init__(self, recs): self.recs=recs
        def __len__(self): return len(self.recs)
        def __getitem__(self,ix):
            r=self.recs[ix]; raw=dataset[r["index"]]["image"]
            img=raw.convert("RGB") if isinstance(raw,Image.Image) else Image.open(raw).convert("RGB")
            pixels=processor(img,return_tensors="pt").pixel_values.squeeze(0)
            text=task_token+json.dumps(r["target"],ensure_ascii=False,separators=(",",":"))+processor.tokenizer.eos_token
            ids=processor.tokenizer(text,add_special_tokens=False,truncation=False,return_tensors="pt").input_ids.squeeze(0)
            if len(ids)>MAX_TARGET_TOKENS: raise ValueError(f"Target JSON untuk record {r['index']} melebihi MAX_TARGET_TOKENS; naikkan limit agar JSON tidak terpotong.")
            labels=ids.clone(); labels[labels==processor.tokenizer.pad_token_id]=-100
            return pixels,labels
    def collate(batch):
        px=torch.stack([x[0] for x in batch]); labels=torch.nn.utils.rnn.pad_sequence([x[1] for x in batch],batch_first=True,padding_value=-100)
        return px,labels
    train_loader=DataLoader(KTPDonutDataset(train_records),batch_size=TRAIN_BATCH_SIZE,shuffle=True,collate_fn=collate)
    val_loader=DataLoader(KTPDonutDataset(val_records),batch_size=1,shuffle=False,collate_fn=collate)
    model=VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
    model.decoder.resize_token_embeddings(len(processor.tokenizer))
    model.config.decoder_start_token_id=processor.tokenizer.bos_token_id
    model.config.pad_token_id=processor.tokenizer.pad_token_id
    model.config.eos_token_id=processor.tokenizer.eos_token_id
    model.config.vocab_size=model.decoder.config.vocab_size
    model.gradient_checkpointing_enable()
    model.config.use_cache=False
    model.to("cuda")
    optimizer=AdamW(model.parameters(),lr=LEARNING_RATE)
    epochs=QUICK_EPOCHS if RUN_MODE=="QUICK_TEST" else FULL_EPOCHS
    steps=max(1,(len(train_loader)*epochs+GRAD_ACCUM_STEPS-1)//GRAD_ACCUM_STEPS)
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=max(1,steps//20),num_training_steps=steps)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    ckpt=dirs["checkpoints"]/"last.pt"; best_path=dirs["checkpoints"]/"best"
    start_epoch=0; best_val=float("inf"); stale=0
    if ckpt.exists():
        state=torch.load(ckpt,map_location="cuda",weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        start_epoch=state["epoch"]+1; best_val=state.get("best_val",best_val); print("Resuming epoch",start_epoch+1)
    log_path=dirs["logs"]/"training.jsonl"
    for epoch in range(start_epoch,epochs):
        model.train(); running=0.0; optimizer.zero_grad(set_to_none=True)
        for step,(pixels,labels) in enumerate(train_loader):
            pixels,labels=pixels.cuda(non_blocking=True),labels.cuda(non_blocking=True)
            with torch.autocast("cuda",dtype=torch.float16): loss=model(pixel_values=pixels,labels=labels).loss/GRAD_ACCUM_STEPS
            scaler.scale(loss).backward(); running += loss.item()*GRAD_ACCUM_STEPS
            if (step+1)%GRAD_ACCUM_STEPS==0 or step+1==len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()
        model.eval(); vals=[]
        with torch.no_grad():
            for pixels,labels in val_loader:
                with torch.autocast("cuda",dtype=torch.float16): vals.append(float(model(pixel_values=pixels.cuda(),labels=labels.cuda()).loss))
        val_loss=sum(vals)/max(1,len(vals)); record={"epoch":epoch+1,"train_loss":running/max(1,len(train_loader)),"validation_loss":val_loss,"lr":scheduler.get_last_lr()[0]}
        with log_path.open("a",encoding="utf8") as f: f.write(json.dumps(record)+"\\n")
        torch.save({"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"best_val":best_val},ckpt)
        processor.save_pretrained(dirs["processor"])
        print(record)
        if val_loss<best_val:
            best_val=val_loss; stale=0
            model.save_pretrained(best_path); processor.save_pretrained(best_path)
        else: stale+=1
        if stale>=3: print("Early stopping"); break
    model=VisionEncoderDecoderModel.from_pretrained(best_path).to("cuda")
    processor=DonutProcessor.from_pretrained(best_path)
    processor.image_processor.size={"height":IMAGE_SIZE[0],"width":IMAGE_SIZE[1]}
'''),
        md("## 6. Test metrics: JSON, field, document, NIK/tanggal, CER"),
        py('''if RUN_MODE != "EXPORT_ONLY":
    def norm(x): return "" if x is None else str(x).strip().casefold()
    def cer(a,b):
        a,b=norm(a),norm(b); prev=list(range(len(b)+1))
        for i,ca in enumerate(a,1):
            cur=[i]
            for j,cb in enumerate(b,1): cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
            prev=cur
        return prev[-1]/max(1,len(a))
    fields={key:{"tp":0,"fp":0,"fn":0,"exact":0,"n":0} for key in SCHEMA}; json_ok=doc_ok=nik_ok=date_ok=0; cer_values=[]; comparisons=[]
    model.eval()
    for r in test_records:
        raw=dataset[r["index"]]["image"]; img=raw.convert("RGB") if isinstance(raw,Image.Image) else Image.open(raw).convert("RGB")
        pixels=processor(img,return_tensors="pt").pixel_values.cuda()
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16): generated=model.generate(pixels,decoder_start_token_id=model.config.decoder_start_token_id,max_new_tokens=MAX_TARGET_TOKENS)
        decoded=processor.batch_decode(generated,skip_special_tokens=True)[0]
        decoded=decoded.replace(task_token,"").strip()
        try:
            pred=json.loads(decoded); json_ok+=1
        except Exception: pred={}
        gt=r["target"]; exact=[]
        for key in SCHEMA:
            ok=norm(pred.get(key))==norm(gt.get(key)); exact.append(ok)
            c=fields[key]
            c["tp"] += int(ok and bool(gt.get(key)))
            c["fp"] += int(not ok and bool(pred.get(key)))
            c["fn"] += int(not ok and bool(gt.get(key)))
            c["exact"] += int(ok); c["n"] += 1
            if isinstance(gt.get(key),str): cer_values.append(cer(pred.get(key),gt.get(key)))
        doc=all(exact); doc_ok+=int(doc); nik_ok+=int(norm(pred.get("nik"))==norm(gt.get("nik"))); date_ok+=int(norm(pred.get("tanggal_lahir"))==norm(gt.get("tanggal_lahir")))
        comparisons.append({"image_index":r["index"],"ground_truth":gt,"prediction":pred,"json_parse_success":bool(pred)})
    fmetrics={k:{"exact_match":v["exact"]/(v["n"] or 1),"precision":v["tp"]/(v["tp"]+v["fp"] or 1),"recall":v["tp"]/(v["tp"]+v["fn"] or 1),"f1":2*v["tp"]/(2*v["tp"]+v["fp"]+v["fn"] or 1)} for k,v in fields.items()}
    metrics={"test_documents":len(test_records),"json_parse_success_rate":json_ok/max(1,len(test_records)),"document_exact_match":doc_ok/max(1,len(test_records)),"nik_exact_match":nik_ok/max(1,len(test_records)),"birth_date_exact_match":date_ok/max(1,len(test_records)),"field_metrics":fmetrics,"mean_character_error_rate":sum(cer_values)/max(1,len(cer_values)),"comparisons":comparisons}
    (dirs["evaluation"]/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
    for cmp in comparisons[:3]:
        raw=dataset[cmp["image_index"]]["image"]; display(raw)
        print("GT",json.dumps(cmp["ground_truth"],ensure_ascii=False)); print("PRED",json.dumps(cmp["prediction"],ensure_ascii=False))
    print(json.dumps({k:v for k,v in metrics.items() if k!="comparisons"},ensure_ascii=False,indent=2))
'''),
        md("## 7. ONNX investigation/export dan parity — tidak ada klaim sampai lolos"),
        py('''# EXPORT_ONLY: set CHECKPOINT_DIR ke folder model terlatih di Drive.
CHECKPOINT_DIR = dirs["checkpoints"] / "best"
if RUN_MODE == "EXPORT_ONLY":
    if not CHECKPOINT_DIR.exists(): raise FileNotFoundError(f"Checkpoint tidak ditemukan: {CHECKPOINT_DIR}")
    from transformers import VisionEncoderDecoderModel, DonutProcessor
    model=VisionEncoderDecoderModel.from_pretrained(CHECKPOINT_DIR).eval().cpu()
    processor=DonutProcessor.from_pretrained(CHECKPOINT_DIR)
    print("Donut autoregressive encoder-decoder export bergantung pada Optimum/Transformers opset dan cache decoder support.")
try:
    from optimum.exporters.onnx import main_export
    onnx_dir=dirs["model"]/"onnx_candidate"
    # Optimum Donut-Swin support exists, but full autoregressive decoder/KV cache must still pass parity.
    main_export(str(CHECKPOINT_DIR), output=onnx_dir, task="image-to-text", opset=17, do_validation=True)
    import onnx
    onnx_files=list(onnx_dir.glob("*.onnx"))
    if not onnx_files: raise RuntimeError("Exporter tidak menghasilkan ONNX graph")
    for graph in onnx_files: onnx.checker.check_model(str(graph))
    raise RuntimeError("Graph checker lolos; parity/autoregressive KV-cache belum tervalidasi otomatis. Tidak mempromosikan artefak sebagai Android-ready.")
except Exception as exc:
    (dirs["reports"]/"onnx_export_status.json").write_text(json.dumps({"status":"not_validated","error":str(exc),"checkpoint":str(CHECKPOINT_DIR)},indent=2))
    print("ONNX export belum tervalidasi; kandidat tidak dianggap deployable:",repr(exc))
'''),
        md("## 8. Manifest, checksums, atribusi, dan catatan Android"),
        py('''import hashlib
def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
manifest={"model":"Donut fine-tune KTP","base_model":MODEL_ID,"base_model_license":"MIT","dataset":DATASET_REPO,"dataset_revision":DATASET_REVISION,"dataset_license":"CC BY 4.0","input":"RGB image","output":"JSON object with string|null values","image_size":list(IMAGE_SIZE),"run_mode":RUN_MODE,"onnx_status":"not validated unless explicit parity report exists","artifacts":[]}
for root_name in ["model","processor","schema","evaluation","android"]:
    for path in dirs[root_name].rglob("*"):
        if path.is_file(): manifest["artifacts"].append({"path":str(path.relative_to(drive_root)),"sha256":sha256(path),"bytes":path.stat().st_size})
(dirs["reports"]/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
(dirs["reports"]/"DATA_ATTRIBUTION.txt").write_text("Dataset: cloverx-id/indonesian-id-card-dummy (original: cloverxion/KTP-INDONESIA-INDONESIAN-ID-CARD-DUMMY-24K), creator attribution per dataset cards: Silver Moon (cloverxion) and Earl Pan (thirdprince-id). License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Model base: naver-clova-ix/donut-base, MIT. Verify upstream terms before redistribution.\\n")
(dirs["android"]/"README.md").write_text("Android offline integration is blocked until ONNX autoregressive decoder + tokenizer loop pass parity on target devices. Current notebook does not claim deploy readiness. Expo integration requires matching tokenizer, image resize/normalize, BOS/task token, EOS, and JSON validation in a native runtime.\\n")
print("Outputs:",drive_root)
'''),
    ]
    book = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.x"}}, "nbformat": 4, "nbformat_minor": 5}
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    (NOTEBOOKS / "KTP_AI_Colab.ipynb").write_text(json.dumps(book, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for old in NOTEBOOKS.glob("0[1-7]_*.ipynb"): old.unlink()
    print("Built one notebook:", NOTEBOOKS / "KTP_AI_Colab.ipynb")


if __name__ == "__main__":
    main()
