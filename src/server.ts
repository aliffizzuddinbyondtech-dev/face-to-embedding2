import express from "express";
import * as faceapi from "face-api.js";
import canvas from "canvas";
import path from "path";
import fetch from "node-fetch";

const { Canvas, Image, ImageData } = canvas;
faceapi.env.monkeyPatch({
  Canvas: Canvas as any,
  Image: Image as any,
  ImageData: ImageData as any,
  fetch: fetch as any,
});

const app = express();
const PORT = 3000;

const MODEL_URL = path.join(__dirname, "..", "models");

const loadModels = async () => {
  await faceapi.nets.ssdMobilenetv1.loadFromDisk(MODEL_URL);
  await faceapi.nets.faceLandmark68Net.loadFromDisk(MODEL_URL);
  await faceapi.nets.faceRecognitionNet.loadFromDisk(MODEL_URL);
};

loadModels().then(() => console.log("Models loaded"));

app.get("/extract", async (req, res) => {
  try {
    const imageUrl = req.query.data as string;
    if (!imageUrl) return res.status(400).json({ error: "Missing image URL" });

    const img = await canvas.loadImage(imageUrl);

    const detection = await faceapi
      .detectSingleFace(img as any)
      .withFaceLandmarks()
      .withFaceDescriptor();

    if (!detection) return res.status(404).json({ error: "No face detected" });

    return res.json({ embedding: Array.from(detection.descriptor) });
  } catch (err: any) {
    console.error(err);
    return res.status(500).json({ error: err.message });
  }
});

app.listen(PORT, () => console.log(`Server running on http://localhost:${PORT}`));
