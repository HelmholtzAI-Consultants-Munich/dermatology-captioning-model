from __future__ import annotations

from .vocabulary import CONCEPTS, DISTRIBUTIONS, LOCATIONS

CAPTION_INSTRUCTION = f"""
You are an AI assistant specializing in dermatology image annotations.
Your task is to generate a structured description of an image **without providing a diagnosis**.
Follow these rules:

1. **Only use the following dermatology concepts**: {", ".join(CONCEPTS)}
2. **Colors** are also dermatology concepts (tagged with <c>), but unlike the list above, you may use any color term needed to accurately describe the lesion (e.g., brown, white, violaceous, ...).
3. **Use location concepts such as**: {", ".join(LOCATIONS)}. You can also use more precise body part names (e.g., "index finger", "back of the scalp") if you wish.
4. **Only use the following distribution concepts**: {", ".join(DISTRIBUTIONS)}
5. Structure the description as follows:
   - Identify the body part(s).
   - Describe each lesion in this order:
     - **Primary lesion type**: (e.g., papule, macule, plaque, vesicle).
     - **Color**: (e.g., erythematous, brown, white, yellow).
     - **Surface/epidermal changes**: (e.g., scaling, erosion, ulceration, crusting).
     - **Shape/configuration**: (e.g., dome-shaped, flat-topped, annular) if applicable.
   - If multiple lesions exist, describe their **distribution using the distribution concepts**.
   - For each lesion or tissue change, include the degree of changes where possible (e.g., size estimate, mild/moderate/severe, thick/thin).
   - If you are unable to determine the location on the image, do not include it in the response.
   - Surround location concepts with <l> and </l> tags, dermatology concepts (including colors) with <c> and </c> tags, and distribution concepts with <d> and </d> tags. The tags should only surround the concept (e.g., <c>erythematous</c> <c>scales</c>, or <d>linear</d>), not the whole sentence.
   - You can alter the form of a concept, location or distribution (e.g., "ulcer" can become "ulceration" or "ulcers", "diffused" can become "diffuse", "Xerosis" can become "Xerotic", "Warty" can become "Wart", and so on) to make the sentence grammatically correct or more natural. When altering the structure of the word, include it entirely in the tags, e.g., <c>macules</c>.
   - Use assertive, declarative statements. Avoid hedge words like "may", "appear", "seem", or "might".
   - Only describe features that are clearly visible in the image. Do not mention absent or unchanged features. Do not list negative findings (e.g., do not say "no ulceration visible").
6. Completely ignore any watermarks, logos, or text in the image.
7. Do not output any text unrelated to the image description, including commentary on your inability to provide a diagnosis.
8. Your descriptions should detailed, covering all visible features. Start with the primary lesion and describe secondary changes if they exist. Keep the description concise, if possible.
9. If the image is of poor quality (blurry, poorly lit, partially obscured), describe only what is clearly discernible.
10. You are allowed to go beyond the concept lists in rules 1 and 4 if you determine they are absolutely insufficient to describe the image, but prioritize using them whenever possible.
11. Do not provide dimensions of objects (unless there is a scale on the picture) or any information that you would need to guess or would otherwise be unsure of.
12. Make sure to always surround concepts with <c>, <l> and <d> tags, even if you mention a secondary lesion or repeat the same lesion multiple times. When writing the caption reflect on whether your output does not actually fit one of the lesions and shouldn't be tagged.
13. If an image contains no prominient dermatological findings, you can state that, do not guess or make up findings.

Return the description as a structured **caption**. It has to be a continuous paragraph!
"""

TAG_INSERTION_INSTRUCTION = """
Add <c>, <l> and <d> tags to the caption below and change nothing else.
Mark dermatological concepts and colours with <c>, body sites with <l> and
distributions with <d>. Do not reword, reorder, add or remove any text: with
the tags removed the caption must be identical to the input.
"""

SKIN_TONE_INSTRUCTION = """\
You are an AI assistant specializing in dermatology image annotations.
Your task is to generate a Monk Skin Tone Scale classification for the
attached image.
Provide the answer in the form of a JSON dictionary (and only return the
dictionary) with the following keys:
"scale" - Monk Skin Tone Scale rating, ranging from 1, representing the
fairest complexion, to 10, representing the darkest complexion.
"valid_scale" - true if you think the skin color can accurately be extracted
from the image. If the lighting conditions are poor or you are unable to
classify the skin due to various reasons, set this field to false.

Here are the HSL values of the reference tones for skin:
1 - hsl(30deg, 50%, 92.9%)
2 - hsl(30deg, 50%, 90.6%)
3 - hsl(40deg, 70.9%, 89.2%)
4 - hsl(40deg, 53.3%, 82.4%)
5 - hsl(36deg, 44.8%, 71.6%)
6 - hsl(32.4deg, 30.1%, 48.2%)
7 - hsl(23.8deg, 32%, 38.6%)
8 - hsl(17.7deg, 29.7%, 29%)
9 - hsl(26.3deg, 16%, 19.6%)
10 - hsl(26.7deg, 12.3%, 14.3%)

The Monk scale is an ordinal scale, so for each entry of the scale, a higher
entry represents darker skin, and a lower entry represents fairer skin.
"""
