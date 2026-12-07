#: Morphology, surface, shape, pattern and pigmentation terms.
CONCEPTS = [
    "Vesicle", "Papule", "Macule", "Plaque", "Abscess", "Pustule", "Bulla",
    "Patch", "Nodule", "Wheal", "Tumor", "Blister", "Ulcer", "Crust",
    "Erosion", "Excoriation", "Atrophy", "Exudate", "Fissure", "Scale",
    "Scar", "Lichenification", "Maceration", "Xerosis", "Telangiectasia",
    "Sclerosis", "Edema", "Hyperkeratotic", "Hyperplastic", "Erosive",
    "Excoriated", "Scarred", "Succulent", "Smooth", "Pedunculated",
    "Exophytic", "Warty", "Dome-shaped", "Flat-topped", "Umbilicated",
    "Acuminate", "Verrucous", "Serpiginous", "Retiform", "Confluent",
    "Symmetric", "Streaky", "Polycyclical", "Irregular",
    "Hyperpigmentation", "Hypopigmentation", "Depigmentation",
    "Translucent", "Skin-colored", "Onycholysis", "Trachyonychia",
    "Collarette of scales", "Subcutaneous masses",
]

#: Body sites. More precise sites than these are permitted.
LOCATIONS = [
    "Face", "Scalp", "Vertex", "Hairline", "Forehead", "Eyelids", "Sclerae",
    "Nose", "Cheeks", "Chin", "Ear", "Ear helix", "Lips", "Upper lip",
    "Lower lip", "Vermillion", "Corner of the mouth", "Tongue",
    "Buccal mucosa", "Gingiva", "Soft palate", "Mouth", "Lower teeth",
    "Neck", "Chest", "Breast", "Abdomen", "Back", "Axilla", "Inguinal fold",
    "Upper arm", "Lower arm", "Arms", "Hand", "Back of the hand", "Palm",
    "Fingers", "Distal fingers", "Back of the fingers", "PIP joints",
    "MCP joints", "Thigh", "Knee", "Shin", "Dorsum of the legs", "Foot",
    "Sole", "Medial ankle", "Toe", "Great toe",
    "Medial side of the great toe", "Interdigital space", "Nail",
    "Nail plate", "Nail bed", "Nail fold", "Gluteal", "Genitals", "Vulva",
    "Penis", "Glans penis", "Preputium", "Shaft of the penis", "Scrotum",
]

#: How lesions are spread over the body.
DISTRIBUTIONS = [
    "Symmetrical", "Localized", "Diffused", "Disseminated", "Linear",
    "Solitary", "Multiple", "Grouped", "Grouped islands", "Geographical",
    "Multiple disseminated", "Multiple grouped", "Multiple linear",
]

#: Tag name for each component type, as it appears in a caption.
TAGS = {"c": "concepts", "l": "locations", "d": "distributions"}

VOCABULARIES = {"concepts": CONCEPTS, "locations": LOCATIONS,
                "distributions": DISTRIBUTIONS}
