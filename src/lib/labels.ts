/** Zero-shot tag vocabulary. Each label is embedded once as "a photo of {label}". */
export const LABELS = [
  "mountains", "beach", "ocean", "lake", "river", "waterfall", "forest", "trees", "flowers", "desert",
  "snow", "sunset", "night sky", "clouds", "fog", "field", "road", "bridge", "city", "skyscrapers",
  "street", "architecture", "building interior", "house", "church", "dog", "cat", "bird", "horse",
  "wildlife", "insect", "person", "portrait", "crowd", "food", "coffee", "drinks", "laptop", "desk",
  "book", "phone", "car", "bicycle", "boat", "train", "airplane", "rocks", "plants", "fruit",
  "music", "sports", "abstract texture", "black and white photo",
] as const;

export const EXAMPLE_QUERIES = [
  "a dog on the grass",
  "palm trees on a beach",
  "a waterfall in the forest",
  "someone working on a laptop",
  "a cup of coffee",
  "foggy mountains",
  "an old bridge",
  "a quiet city street",
];

export const prompt = (label: string) => `a photo of ${label}`;
