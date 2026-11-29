# Video Violence Screening

A Streamlit app that screens a video for possible violence and reports flagged time ranges with model confidence estimates. It uses OpenCV to read video and a pretrained 3D ResNet-18 checkpoint fine-tuned on RWF-2000.

> **Review aid only:** this model can make mistakes. Its output is not proof of violence, a calibrated measure of danger, or a substitute for human judgment. Vigorous activity such as sports may be flagged.

## Try the hosted app

**Live app:** [violence-detection.streamlit.app](https://violence-detection-h89eqjcaqxhee3jpzf7jdt.streamlit.app/)

The app is hosted on Streamlit Community Cloud from the `main.py` entry point in this repository. The first analysis may take time because the app downloads the model checkpoint (about 400 MB) if it is not already cached.

### Privacy when using the hosted app

When you use the hosted version, the video you upload is sent to the Streamlit-hosted app process for analysis; it is **not** processed only on your own computer. Do not upload private or sensitive videos unless you are comfortable sharing them with the hosting service under its terms. This project does not intentionally save or publish uploaded videos, and it currently does not create downloadable violence clips. See Streamlit's [privacy policy](https://streamlit.io/privacy-policy) for information about the hosting service.

If you run the app on your own computer, uploads are handled by your local Streamlit process instead.

## What it can do now

- Accept one video at a time in MP4, MOV, AVI, or MKV format. Actual codec support depends on the OpenCV build.
- Let you set the flagging threshold from 10% to 90% (default 50%).
- Analyze overlapping 2.5-second windows, advancing by 1 second, sampling 16 frames per window.
- Show analysis progress and report whether any windows exceeded the threshold.
- Display flagged time ranges and the highest model confidence for each merged range.
- Use CUDA when available; otherwise run inference on CPU. The hosted service may not provide a GPU.

The displayed confidence is a model estimate, not a calibrated probability that violence occurred. Adjacent flagged windows are joined into a single time range. The time ranges are approximate and are not precise incident boundaries.

## Run locally

Python 3.10 or later is recommended. From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run main.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. On first analysis, the app downloads the model checkpoint from Hugging Face (about 400 MB); later runs reuse the cached file. The default Streamlit upload-size limit applies.

## Model and dataset notes

- Checkpoint: [`Abdullahtahir11/rwf2000-violence-detection-3dresnet`](https://huggingface.co/Abdullahtahir11/rwf2000-violence-detection-3dresnet), an RWF-2000-fine-tuned 3D ResNet-18.
- The model card reports 90% accuracy and 0.9649 ROC-AUC on RWF-2000. These results are self-reported and may not generalize to other footage.
- RWF-2000 raw videos are not publicly distributed from the dataset project page; dataset access requires approval and has redistribution/commercial-use restrictions. This app does not automatically download raw dataset videos.

## Future scope (not implemented yet)

1. **Add a severity/intensity metric.** Develop a clear metric that summarizes a video or its time windows on a calm-to-more-violent scale. Decide how to aggregate model outputs, validate the metric against appropriate reviewed examples, and communicate uncertainty. This would be an experimental estimate, not a definitive judgment about how dangerous a situation is.
2. **Save or export flagged video portions.** Use detected timestamps to extract the corresponding video clips, and offer them for review or download alongside the timestamps and confidence estimates. The current app reports time ranges only; it does not extract, save, or export clips.

## Limitations

- The model can produce false positives and false negatives, including flags on sports or other vigorous movement.
- Confidence scores and timestamp ranges are approximate; always have a person review the source footage.
- The project currently analyzes one video at a time and does not create an annotated copy or save flagged clips.
