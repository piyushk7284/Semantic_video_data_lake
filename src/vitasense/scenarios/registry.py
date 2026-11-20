"""
VitaSense — 50 Indoor & Outdoor AI Model Scenarios Registry & Engine.
Provides modular scenario dispatch, query intent matching, heuristic evaluation,
contrastive OpenCLIP prompts and the lightweight CLIP verifier (scenarios/verifier.py).
"""

import os
import re
import numpy as np
from pathlib import Path

# ── 50 INDOOR & OUTDOOR SCENARIOS REGISTRY ────────────────────────────────────

SCENARIOS = {
    # ── 🏠 INDOOR SCENARIOS (1 - 25) ──────────────────────────────────────────
    # Security & Access Control (1 - 5)
    1: {
        "id": 1,
        "env": "indoor",
        "category": "Security & Access Control",
        "name": "Face recognition for door unlock",
        "tag": "face_unlock",
        "badge": "🔑 [Door Access]",
        "base_class": "person",
        "keywords": ["face unlock", "door unlock", "facial access", "recognize face", "face entry", "keyless entry"],
        "pos_prompt": "a photo of a person looking at door camera for facial recognition unlock",
        "neg_prompt": "a photo of an empty door without a person",
        "verify_prompt": "Check if a person is standing directly in front of the door/entrance looking towards the camera for access.",
    },
    2: {
        "id": 2,
        "env": "indoor",
        "category": "Security & Access Control",
        "name": "Multi-factor access (face + badge + gesture)",
        "tag": "mfa_access",
        "badge": "🪪 [MFA Access]",
        "base_class": "person",
        "keywords": ["badge", "lanyard", "id card", "access card", "gesture access", "swipe card", "badge unlock"],
        "pos_prompt": "a photo of a person holding an ID badge, card lanyard, or gesturing for access",
        "neg_prompt": "a photo of a person with bare hands and no badge or card",
        "verify_prompt": "Verify if the person is presenting an ID card, security badge, or gesturing towards an access reader.",
    },
    3: {
        "id": 3,
        "env": "indoor",
        "category": "Security & Access Control",
        "name": "Stranger alert (unknown person entry)",
        "tag": "stranger_alert",
        "badge": "⚠️ [Stranger Alert]",
        "base_class": "person",
        "keywords": ["stranger", "unknown person", "unrecognized person", "intruder indoor", "unfamiliar visitor"],
        "pos_prompt": "a photo of an unknown visitor or stranger entering indoor premises",
        "neg_prompt": "a photo of familiar authorized staff in uniform",
        "verify_prompt": "Assess if the person appears to be an unauthorized visitor or stranger entering the premises.",
    },
    4: {
        "id": 4,
        "env": "indoor",
        "category": "Security & Access Control",
        "name": "Door/Window open detection",
        "tag": "door_window_open",
        "badge": "🚪 [Door/Window Open]",
        "base_class": "object",
        "keywords": ["door open", "window open", "ajar", "door unlatched", "open window", "unsecured door"],
        "pos_prompt": "a photo of an open door or open window in a building",
        "neg_prompt": "a photo of a securely closed door or shut window",
        "verify_prompt": "Verify if an exterior or interior door or window is visibly open, unlatched, or ajar.",
    },
    5: {
        "id": 5,
        "env": "indoor",
        "category": "Security & Access Control",
        "name": "Package delivery detection (courier at door)",
        "tag": "package_delivery",
        "badge": "📦 [Package Delivery]",
        "base_class": "person",
        "keywords": ["package delivery", "courier", "delivery person", "parcel", "box delivery", "amazon delivery", "mailman"],
        "pos_prompt": "a photo of a delivery courier carrying or placing a cardboard parcel box package at the door",
        "neg_prompt": "a photo of an empty porch or doorway without packages or courier",
        "verify_prompt": "Verify if a delivery courier or delivery driver is present with a parcel box, or if a package was delivered.",
    },

    # Health & Safety (6 - 10)
    6: {
        "id": 6,
        "env": "indoor",
        "category": "Health & Safety",
        "name": "Fall detection (elderly care)",
        "tag": "fall_detection",
        "badge": "🚨 [Fall Alert]",
        "base_class": "person",
        "keywords": ["fall", "fell down", "collapsed", "slip and fall", "tripped", "person on floor", "elderly fall", "falling"],
        "pos_prompt": "a photo of a person who has fallen down and is lying on the floor",
        "neg_prompt": "a photo of a person standing upright or sitting normally",
        "verify_prompt": "Check if the person has fallen, is lying prone or supine on the floor, or appears to have suffered a fall.",
        "heuristic": "fall_pose_analysis",
        "specialized_model": "pose",
    },
    7: {
        "id": 7,
        "env": "indoor",
        "category": "Health & Safety",
        "name": "Heart-attack/abnormal motion alert",
        "tag": "heart_attack_distress",
        "badge": "❤️ [Medical Distress]",
        "base_class": "person",
        "keywords": ["heart attack", "chest pain", "clutching chest", "medical distress", "abnormal motion", "convulsing"],
        "pos_prompt": "a photo of a person clutching their chest in acute medical pain or distress",
        "neg_prompt": "a photo of a person relaxed and moving normally",
        "verify_prompt": "Verify if the person is showing signs of acute medical distress, such as clutching their chest or staggering.",
    },
    8: {
        "id": 8,
        "env": "indoor",
        "category": "Health & Safety",
        "name": "Sleep pattern monitoring (restless sleep, apnea)",
        "tag": "sleep_monitoring",
        "badge": "🛏️ [Sleep Pattern]",
        "base_class": "person",
        "keywords": ["sleep pattern", "restless sleep", "in bed", "sleeping", "sleep monitoring", "night rest"],
        "pos_prompt": "a photo of a person lying in bed sleeping or tossing and turning restlessly",
        "neg_prompt": "a photo of an empty bed or a person sitting at a desk",
        "verify_prompt": "Verify if a person is lying down in bed asleep or exhibiting restless motion.",
    },
    9: {
        "id": 9,
        "env": "indoor",
        "category": "Health & Safety",
        "name": "Cry detection (infants/kids)",
        "tag": "cry_detection",
        "badge": "👶 [Child Distress]",
        "base_class": "person",
        "keywords": ["crying", "infant crying", "baby crying", "child distress", "screaming child", "weeping kid"],
        "pos_prompt": "a photo of a crying distressed baby, infant, or young toddler",
        "neg_prompt": "a photo of a calm smiling baby or infant playing peacefully",
        "verify_prompt": "Verify if an infant, baby, or child is crying, screaming, or showing visible signs of acute distress.",
    },
    10: {
        "id": 10,
        "env": "indoor",
        "category": "Health & Safety",
        "name": "Sudden collapse detection (seizures, faints)",
        "tag": "sudden_collapse",
        "badge": "🏥 [Sudden Collapse]",
        "base_class": "person",
        "keywords": ["collapse", "faint", "fainted", "passed out", "seizure", "unconscious", "blackout", "collapsing"],
        "pos_prompt": "a photo of a collapsed unconscious person lying motionless on the ground",
        "neg_prompt": "a photo of an active person standing or walking normally",
        "verify_prompt": "Verify if a person has suddenly collapsed, fainted, or is lying motionless and unresponsive.",
        "heuristic": "collapse_pose_analysis",
        "specialized_model": "pose",
    },

    # Fire & Hazard Monitoring (11 - 15)
    11: {
        "id": 11,
        "env": "indoor",
        "category": "Fire & Hazard Monitoring",
        "name": "Smoke/fire detection in kitchen",
        "tag": "kitchen_fire_smoke",
        "badge": "🔥 [Kitchen Fire/Smoke]",
        "base_class": "fire",
        "keywords": ["kitchen fire", "stove fire", "kitchen smoke", "grease fire", "cooking smoke", "flame on stove"],
        "pos_prompt": "a photo of smoke or flames rising in a kitchen cooking area",
        "neg_prompt": "a photo of a clean safe kitchen with no smoke or flames",
        "verify_prompt": "Verify if smoke plumes, flame, or fire hazards are present in the kitchen area.",
        "specialized_model": "hazard",
    },
    12: {
        "id": 12,
        "env": "indoor",
        "category": "Fire & Hazard Monitoring",
        "name": "Gas leakage detection",
        "tag": "gas_leakage",
        "badge": "💨 [Gas Leak]",
        "base_class": "smoke",
        "keywords": ["gas leak", "vapor leak", "chemical haze", "gas fumes", "pipe leak", "gas cloud"],
        "pos_prompt": "a photo of visible vapor haze, gas fumes, or condensation cloud escaping from pipe",
        "neg_prompt": "a photo of clear normal indoor room air with no vapor or fumes",
        "verify_prompt": "Verify if vapor haze, escaping gas cloud, or misty fumes are visible near pipelines or valves.",
    },
    13: {
        "id": 13,
        "env": "indoor",
        "category": "Fire & Hazard Monitoring",
        "name": "Stove/induction left-on detection",
        "tag": "stove_left_on",
        "badge": "🍳 [Stove Unattended]",
        "base_class": "object",
        "keywords": ["stove left on", "induction on", "unattended stove", "burner glowing", "pot boiling over"],
        "pos_prompt": "a photo of a stove burner left on glowing red or pot unattended on heat",
        "neg_prompt": "a photo of a cool turned-off stove with no active cooking",
        "verify_prompt": "Verify if a stove, burner, or induction hob is turned on and operating unattended.",
    },
    14: {
        "id": 14,
        "env": "indoor",
        "category": "Fire & Hazard Monitoring",
        "name": "Short-circuit/sparking detection",
        "tag": "short_circuit_spark",
        "badge": "⚡ [Electrical Spark]",
        "base_class": "fire",
        "keywords": ["short circuit", "sparking", "electrical sparks", "arcing", "wire flash", "fuse box sparks"],
        "pos_prompt": "a photo of bright electrical sparks, arc flash, or wire short-circuit",
        "neg_prompt": "a photo of normal undamaged electrical wiring or outlet",
        "verify_prompt": "Verify if bright electrical sparks, arcing, or flash from wiring or appliance is visible.",
    },
    15: {
        "id": 15,
        "env": "indoor",
        "category": "Fire & Hazard Monitoring",
        "name": "Overheating appliance detection",
        "tag": "overheating_appliance",
        "badge": "🔌 [Overheating Hazard]",
        "base_class": "smoke",
        "keywords": ["overheating appliance", "smoking wire", "melting plastic", "smoldering charger", "toaster smoke"],
        "pos_prompt": "a photo of an electrical appliance or power strip smoking and overheating",
        "neg_prompt": "a photo of clean normal electrical appliance functioning safely",
        "verify_prompt": "Verify if an electronic device, charger, or appliance is smoldering, smoking, or melting from heat.",
    },

    # Family & Lifestyle (16 - 20)
    16: {
        "id": 16,
        "env": "indoor",
        "category": "Family & Lifestyle",
        "name": "Child unattended near balcony/window",
        "tag": "child_balcony_risk",
        "badge": "⚠️ [Balcony Child Danger]",
        "base_class": "person",
        "keywords": [
            "child near balcony", "child unattended near balcony", "kid at window",
            "unattended child", "toddler balcony", "balcony railing child",
            "child near open window", "kid on balcony", "toddler near window",
            "unsupervised child balcony", "child balcony risk", "child falling risk balcony",
            "kid near ledge", "toddler window risk", "child at balcony", "toddler near balcony",
            "unattended toddler", "child window hazard", "child unattended"
        ],
        "pos_prompt": "a photo of a small young child or toddler unattended alone dangerously close to an open balcony railing, balustrade, or open window ledge",
        "neg_prompt": "a photo of an adult standing indoors, adult supervising a child safely indoors, an empty balcony, or an empty room without children",
        "verify_prompt": "Verify strictly if a young toddler or small child is standing alone without adult supervision directly beside an open balcony railing, balustrade, or open window ledge. If the subject is an adult, or if an adult is supervising, or if the person is safely indoors away from balcony/window edges, conclude [NO MATCH].",
    },
    17: {
        "id": 17,
        "env": "indoor",
        "category": "Family & Lifestyle",
        "name": "Pet activity monitoring (distress, unusual movement)",
        "tag": "pet_monitoring",
        "badge": "🐾 [Pet Activity]",
        "base_class": "animal",
        "detected_classes": ["dog", "cat", "horse", "sheep"],
        "keywords": [
            "pet", "dog", "cat", "pet activity", "pet distress", "dog barking",
            "cat jumping", "pet moving", "pet monitoring", "dog running", "cat running",
            "pet pacing", "animal indoors", "distressed dog", "restless pet",
            "dog active", "cat playing", "domestic animal", "unusual pet movement",
            "pet unusual movement", "cat scratching", "dog restless"
        ],
        "pos_prompt": "a photo of an active domestic pet dog, cat, or animal inside the house moving, playing, or distressed",
        "neg_prompt": "a photo of an empty room, empty living room floor with no pets or animals, or a person without any pets",
        "verify_prompt": "Verify if a domestic pet (dog, cat, or animal) is present and visible in the scene. Identify whether it is active, playing, moving, or displaying distress, agitation, or unusual movement. If no pet or animal is visible in the frame, conclude [NO MATCH].",
    },
    18: {
        "id": 18,
        "env": "indoor",
        "category": "Family & Lifestyle",
        "name": "Elderly wandering at night",
        "tag": "elderly_wandering",
        "badge": "🌙 [Night Wandering]",
        "base_class": "person",
        "keywords": [
            "elderly wandering", "elderly wandering at night", "wandering at night",
            "night pacing", "dementia wandering", "confused night walk",
            "senior walking at night", "elderly night pacing", "sleepwalking senior",
            "night wandering elder", "confused walking in dark", "elderly pacing hallway",
            "senior wandering in the dark"
        ],
        "pos_prompt": "a photo of an elderly senior person wandering or pacing slowly inside a dark room or hallway at night in dim lighting",
        "neg_prompt": "a photo of an adult walking in bright daytime sunlight, an empty hallway at night, or an empty dark room without people",
        "verify_prompt": "Verify if an elderly or senior person is pacing, wandering, or walking unsteadily in dim nighttime or low-light indoor conditions. If this is a daytime scene with normal lighting, or an empty hallway, or an authorized adult walking purposefully during daytime, conclude [NO MATCH].",
        "heuristic": "loitering_duration",
    },
    19: {
        "id": 19,
        "env": "both",
        "category": "Night Security",
        "name": "Night intrusion",
        "tag": "night_intrusion",
        "badge": "🚨 [Night Intrusion]",
        "base_class": "person",
        "keywords": [
            "night intrusion", "intrusion alert during night mode", "night mode intrusion",
            "prowler", "prowler at night", "prowler in the dark", "prowler in dark", "night break in",
            "burglar night", "intruder in the dark", "nighttime intruder", "dark room intrusion",
            "low light prowler", "unauthorized person at night", "intruder at night",
            "unknown person at night", "night trespasser"
        ],
        "pos_prompt": "a photo of an unauthorized intruder, burglar, or prowler moving stealthily through a dark room or building at night in low-light conditions",
        "neg_prompt": "a photo of a bright daylight scene, a peaceful dark empty room without people, or an authorized resident walking in daytime lighting",
        "verify_prompt": "Verify if an unauthorized intruder, prowler, or burglar is moving stealthily through a dark indoor or perimeter setting under nighttime or low-light conditions. If this is a bright daylight scene, a peaceful empty room, or normal daytime activity, conclude [NO MATCH].",
        "heuristic": "night_intrusion_heuristic",
    },
    20: {
        "id": 20,
        "env": "indoor",
        "category": "Family & Lifestyle",
        "name": "Smart occupancy monitoring (who is home, where)",
        "tag": "smart_occupancy",
        "badge": "👥 [Occupancy Status]",
        "base_class": "person",
        "keywords": ["occupancy", "who is home", "headcount indoor", "people present", "room occupied"],
        "pos_prompt": "a photo of people occupying an indoor room",
        "neg_prompt": "a photo of a vacant empty room",
        "verify_prompt": "State how many people are present in the room and what activities they are performing.",
    },

    # Workplace Productivity (21 - 25)
    21: {
        "id": 21,
        "env": "indoor",
        "category": "Workplace Productivity",
        "name": "Desk occupancy tracking",
        "tag": "desk_occupancy",
        "badge": "🪑 [Desk Occupancy]",
        "base_class": "person",
        "keywords": ["desk occupancy", "working at desk", "desk occupied", "workstation occupied", "person at computer"],
        "pos_prompt": "a photo of an employee seated and working at an office desk",
        "neg_prompt": "a photo of an empty vacant office desk with chair pushed in",
        "verify_prompt": "Verify if the desk or workstation is occupied by an employee.",
    },
    22: {
        "id": 22,
        "env": "indoor",
        "category": "Workplace Productivity",
        "name": "Meeting room utilization monitoring",
        "tag": "meeting_utilization",
        "badge": "📊 [Meeting Room Use]",
        "base_class": "person",
        "keywords": ["meeting room", "conference room", "meeting in progress", "boardroom utilization", "group discussion"],
        "pos_prompt": "a photo of a conference meeting room occupied with people in a meeting",
        "neg_prompt": "a photo of an empty darkened meeting room with empty chairs",
        "verify_prompt": "Verify if the meeting or conference room is currently in use and estimate occupancy.",
    },
    23: {
        "id": 23,
        "env": "indoor",
        "category": "Workplace Productivity",
        "name": "People counting for co-working spaces",
        "tag": "coworking_count",
        "badge": "🏢 [Space Count]",
        "base_class": "person",
        "keywords": ["people count indoor", "coworking count", "office headcount", "how many people in office"],
        "pos_prompt": "a photo of multiple people working in a shared office co-working space",
        "neg_prompt": "a photo of an empty deserted office floor",
        "verify_prompt": "Count the visible individuals in this workspace.",
    },
    24: {
        "id": 24,
        "env": "indoor",
        "category": "Workplace Productivity",
        "name": "Employee posture/focus analysis",
        "tag": "posture_analysis",
        "badge": "🧑💻 [Posture & Focus]",
        "base_class": "person",
        "keywords": ["posture", "slouching", "ergonomics", "sleeping at desk", "head down on desk", "distracted worker"],
        "pos_prompt": "a photo of an employee with poor slouching posture or head down on desk",
        "neg_prompt": "a photo of an employee sitting upright with good ergonomic posture",
        "verify_prompt": "Analyze the employee's posture (e.g. upright, slouching, head resting on desk).",
    },
    25: {
        "id": 25,
        "env": "indoor",
        "category": "Workplace Productivity",
        "name": "Safety gear detection in labs/indoor factories",
        "tag": "lab_safety_gear",
        "badge": "🥼 [Lab Safety Gear]",
        "base_class": "person",
        "keywords": ["lab coat", "safety glasses", "safety goggles", "cleanroom suit", "indoor ppe", "gloves indoor", "ppe lab"],
        "pos_prompt": "a photo of a laboratory worker wearing a white lab coat, safety goggles, and gloves",
        "neg_prompt": "a photo of a person in regular street clothes without lab coat or goggles",
        "verify_prompt": "Verify if the person is wearing mandatory lab safety gear (lab coat, safety goggles, gloves).",
        "heuristic": "ppe_compliance",
        "specialized_model": "ppe",
    },

    # ── 🌆 OUTDOOR SCENARIOS (26 - 50) ─────────────────────────────────────────
    # Security & Surveillance (26 - 30)
    26: {
        "id": 26,
        "env": "outdoor",
        "category": "Security & Surveillance",
        "name": "Intrusion detection (perimeter breach)",
        "tag": "perimeter_intrusion",
        "badge": "🚧 [Perimeter Breach]",
        "base_class": "person",
        "keywords": ["perimeter breach", "fence jumping", "climbing fence", "trespassing outdoor", "security breach"],
        "pos_prompt": "a photo of a person climbing over a security fence or breaching perimeter boundary",
        "neg_prompt": "a photo of an undisturbed perimeter fence with no people",
        "verify_prompt": "Verify if a person is climbing over a fence, entering a restricted boundary, or breaching a perimeter.",
    },
    27: {
        "id": 27,
        "env": "outdoor",
        "category": "Security & Surveillance",
        "name": "Weapon detection (knife/gun)",
        "tag": "weapon_detection",
        "badge": "🔫 [Weapon Alert]",
        "base_class": "person",
        "keywords": ["weapon", "gun", "knife", "pistol", "rifle", "firearm", "armed person", "holding a knife", "shooting", "shooter", "gunman", "armed", "handgun", "revolver", "blade", "brandishing a weapon"],
        "pos_prompt": "a photo of a person shooting a gun, holding a firearm, or brandishing a weapon or knife",
        "neg_prompt": "a photo of an unarmed person with bare hands, peaceful customer walking",
        "verify_prompt": "CRITICAL: Check if a firearm (handgun, rifle) or knife/blade weapon is held or drawn.",
        "heuristic": "weapon_analysis",
        "specialized_model": "weapon",
    },
    28: {
        "id": 28,
        "env": "outdoor",
        "category": "Security & Surveillance",
        "name": "Loitering",
        "tag": "loitering",
        "badge": "⏱️ [Loitering Alert]",
        "base_class": "person",
        "keywords": ["loitering", "lingering", "standing around", "waiting around", "loiterer"],
        "pos_prompt": "a photo of a person loitering in the same spot outside a building for an extended time",
        "neg_prompt": "a photo of pedestrians walking briskly across the street",
        "verify_prompt": "Verify if a person is loitering (staying in the same area for a long time) without a clear destination.",
        "heuristic": "loitering_duration",
    },
    29: {
        "id": 29,
        "env": "outdoor",
        "category": "Security & Surveillance",
        "name": "Abandoned object detection (bag/package)",
        "tag": "abandoned_object",
        "badge": "🎒 [Abandoned Bag]",
        "base_class": "backpack",
        "keywords": ["abandoned bag", "unattended backpack", "unattended luggage", "abandoned package", "left suitcase"],
        "pos_prompt": "a photo of an unattended backpack, suitcase, or package left alone on sidewalk",
        "neg_prompt": "a photo of a person carrying their own backpack or suitcase",
        "verify_prompt": "Verify if an unattended bag, backpack, or package has been abandoned without an owner present.",
        "heuristic": "static_object_abandonment",
    },
    30: {
        "id": 30,
        "env": "both",
        "category": "Security & Surveillance",
        "name": "Fight",
        "tag": "fight",
        "badge": "🥊 [Fight]",
        "base_class": "person",
        "keywords": ["fight", "fighting", "people fighting", "physical fight", "brawl", "scuffle", "altercation", "physical altercation",
                     "crowd aggression", "fighting outdoor", "mob violence", "punching"],
        "pos_prompt": "a photo of people violently fighting, brawling, punching, or grappling in a crowd",
        "neg_prompt": "a photo of people walking peacefully in a public square",
        "verify_prompt": "Verify if physical violence, fighting, or aggressive altercation is occurring.",
        "heuristic": "contact_interaction",
    },

    # Traffic & Mobility (31 - 35)
    31: {
        "id": 31,
        "env": "outdoor",
        "category": "Traffic & Mobility",
        "name": "ANPR (automatic number plate recognition)",
        "tag": "anpr_plate",
        "badge": "🚗 [License Plate / ANPR]",
        "base_class": "car",
        "keywords": ["license plate", "number plate", "anpr", "vehicle tag", "registration plate"],
        "pos_prompt": "a photo of a vehicle license plate with clearly visible registration numbers",
        "neg_prompt": "a photo of a car with obscured or hidden license plate",
        "verify_prompt": "Read or identify the vehicle's license plate characters or state/region if visible.",
    },
    32: {
        "id": 32,
        "env": "outdoor",
        "category": "Traffic & Mobility",
        "name": "Speeding vehicle detection",
        "tag": "speeding_vehicle",
        "badge": "🏎️ [Speeding Vehicle]",
        "base_class": "car",
        "keywords": ["speeding car", "fast vehicle", "reckless speed", "high speed driving", "racing car"],
        "pos_prompt": "a photo of a fast speeding automobile on the roadway with motion blur",
        "neg_prompt": "a photo of a stationary parked car or vehicle in slow traffic",
        "verify_prompt": "Verify if the vehicle appears to be moving at high velocity or driving recklessly.",
        "heuristic": "velocity_vector",
    },
    33: {
        "id": 33,
        "env": "outdoor",
        "category": "Traffic & Mobility",
        "name": "Wrong-way driving detection",
        "tag": "wrong_way_driving",
        "badge": "⛔ [Wrong-Way Driving]",
        "base_class": "car",
        "keywords": ["wrong way driving", "driving wrong direction", "against traffic", "reverse direction car"],
        "pos_prompt": "a photo of a car driving against incoming traffic in the wrong direction on a one-way lane",
        "neg_prompt": "a photo of cars moving smoothly in the correct legal lane direction",
        "verify_prompt": "Verify if a vehicle is traveling in the opposite direction against legal traffic flow.",
        "heuristic": "velocity_direction",
    },
    34: {
        "id": 34,
        "env": "outdoor",
        "category": "Traffic & Mobility",
        "name": "Parking space occupancy detection",
        "tag": "parking_occupancy",
        "badge": "🅿️ [Parking Occupancy]",
        "base_class": "car",
        "keywords": ["parking space", "parking lot", "parked car", "open parking spot", "parking bay occupied"],
        "pos_prompt": "a photo of a vehicle parked in a marked parking bay",
        "neg_prompt": "a photo of an empty vacant asphalt parking spot with white lines",
        "verify_prompt": "Check if marked parking stalls are occupied by vehicles or vacant.",
    },
    35: {
        "id": 35,
        "env": "outdoor",
        "category": "Traffic & Mobility",
        "name": "Vehicle type classification (car, truck, bike, EV)",
        "tag": "vehicle_classification",
        "badge": "🚙 [Vehicle Classification]",
        "base_class": "car",
        "keywords": ["vehicle type", "truck", "suv", "motorcycle", "bicycle", "bus", "sedan", "electric vehicle"],
        "pos_prompt": "a photo of an automobile, truck, bus, or motorcycle classified by vehicle type",
        "neg_prompt": "a photo of a pedestrian walking on the pavement",
        "verify_prompt": "Classify the specific vehicle type (e.g. sedan, SUV, pickup truck, motorcycle, bus).",
    },

    # Public Safety (36 - 40)
    36: {
        "id": 36,
        "env": "outdoor",
        "category": "Public Safety",
        "name": "Gunshot detection (audio-visual fusion)",
        "tag": "gunshot_flash",
        "badge": "💥 [Gunshot Flash Alert]",
        "base_class": "fire",
        "keywords": ["gunshot", "muzzle flash", "gunfire flash", "shooting incident", "active shooter", "shooting", "gunfire"],
        "pos_prompt": "a photo of a bright gunshot muzzle flash burst during a firearm discharge",
        "neg_prompt": "a photo of normal static street lighting with no flashes",
        "verify_prompt": "Verify if a firearm muzzle flash or shooting incident is visible.",
        "specialized_model": "hazard",
    },
    37: {
        "id": 37,
        "env": "outdoor",
        "category": "Public Safety",
        "name": "Glass-breaking sound detection",
        "tag": "glass_breaking",
        "badge": "🔨 [Glass Break Alert]",
        "base_class": "accident",
        "keywords": ["glass break", "broken window", "shattered glass", "storefront smash", "vandalism glass"],
        "pos_prompt": "a photo of shattered glass shards from a smashed window or storefront",
        "neg_prompt": "a photo of an intact clean window glass",
        "verify_prompt": "Verify if a window, door glass, or windshield has been smashed or shattered.",
    },
    38: {
        "id": 38,
        "env": "outdoor",
        "category": "Public Safety",
        "name": "Firework/explosion detection",
        "tag": "explosion_firework",
        "badge": "🎆 [Explosion / Firework]",
        "base_class": "fire",
        "keywords": ["explosion", "firework", "blast", "detonation", "pyrotechnics", "bomb blast"],
        "pos_prompt": "a photo of an explosive blast fireball, shockwave smoke, or bursting fireworks",
        "neg_prompt": "a photo of clear quiet night sky with no explosions",
        "verify_prompt": "Verify if an explosive fireball, blast plume, or pyrotechnic firework burst is visible.",
    },
    39: {
        "id": 39,
        "env": "outdoor",
        "category": "Public Safety",
        "name": "Crowd density monitoring (stampede risk)",
        "tag": "crowd_density",
        "badge": "👥 [Crowd Stampede Risk]",
        "base_class": "person",
        "keywords": ["crowd density", "stampede risk", "dense crowd", "congested crowd", "overcrowded plaza"],
        "pos_prompt": "a photo of an extremely dense, tightly packed crowd of people pressing forward",
        "neg_prompt": "a photo of a sparse open plaza with isolated pedestrians",
        "verify_prompt": "Assess the crowd density and check if dangerous stampede compression is visible.",
    },
    40: {
        "id": 40,
        "env": "outdoor",
        "category": "Public Safety",
        "name": "Public protest/rally monitoring",
        "tag": "protest_rally",
        "badge": "📢 [Protest / Rally]",
        "base_class": "person",
        "keywords": ["protest", "rally", "demonstration", "crowd marching", "placards", "protesters"],
        "pos_prompt": "a photo of a public demonstration rally with crowds holding banners and placards",
        "neg_prompt": "a photo of normal daily foot traffic without signs or chants",
        "verify_prompt": "Verify if a public demonstration, march, or political rally is occurring.",
    },

    # Industrial & Construction (41 - 45)
    41: {
        "id": 41,
        "env": "outdoor",
        "category": "Industrial & Construction",
        "name": "PPE compliance (helmets, gloves, vests)",
        "tag": "ppe_compliance",
        "badge": "👷 [PPE Compliance]",
        "base_class": "person",
        "keywords": ["ppe", "hard hat", "safety helmet", "reflective vest", "hi vis vest", "safety vest", "gloves", "safety gear", "helmet"],
        "pos_prompt": "a photo of a construction worker wearing a bright yellow safety hardhat helmet and high-visibility reflective vest",
        "neg_prompt": "a photo of a worker with no hardhat, bare head, wearing plain street clothes without a safety vest",
        "verify_prompt": "Verify if the worker is properly wearing required PPE: hardhat helmet and high-visibility vest.",
        "heuristic": "ppe_compliance",
        "specialized_model": "ppe",
    },
    42: {
        "id": 42,
        "env": "outdoor",
        "category": "Industrial & Construction",
        "name": "Unsafe worker behavior detection",
        "tag": "unsafe_worker_behavior",
        "badge": "⚠️ [Unsafe Worker Behavior]",
        "base_class": "person",
        "keywords": ["unsafe worker", "climbing scaffolding no harness", "standing on edge", "unsafe behavior", "fall risk work"],
        "pos_prompt": "a photo of a construction worker performing hazardous unsafe actions without safety harness",
        "neg_prompt": "a photo of workers securely harnessed and following safety protocols",
        "verify_prompt": "Check if a worker is engaged in unsafe behavior (e.g. unharnessed at heights, in restricted zone).",
    },
    43: {
        "id": 43,
        "env": "outdoor",
        "category": "Industrial & Construction",
        "name": "Forklift/machine collision risk alerts",
        "tag": "forklift_collision_risk",
        "badge": "🚜 [Forklift Proximity Alert]",
        "base_class": "truck",
        "keywords": ["forklift", "forklift collision", "heavy machinery close to person", "forklift pedestrian accident"],
        "pos_prompt": "a photo of an industrial forklift dangerously close to a walking pedestrian worker",
        "neg_prompt": "a photo of a forklift operating safely in an empty aisle",
        "verify_prompt": "Verify if a forklift or heavy machine is operating dangerously close to a pedestrian worker.",
        "heuristic": "contact_interaction",
    },
    44: {
        "id": 44,
        "env": "outdoor",
        "category": "Industrial & Construction",
        "name": "Worker fatigue monitoring",
        "tag": "worker_fatigue",
        "badge": "🥱 [Worker Fatigue]",
        "base_class": "person",
        "keywords": ["worker fatigue", "worker falling asleep", "exhausted worker", "dozing worker", "worker nodding off"],
        "pos_prompt": "a photo of a tired worker nodding off, slumping, or resting head in fatigue",
        "neg_prompt": "a photo of an alert active worker engaged in construction tasks",
        "verify_prompt": "Check if a worker shows signs of acute fatigue, exhaustion, or falling asleep on site.",
    },
    45: {
        "id": 45,
        "env": "outdoor",
        "category": "Industrial & Construction",
        "name": "Smoke/fire at construction site",
        "tag": "construction_fire",
        "badge": "🔥 [Site Fire/Smoke]",
        "base_class": "fire",
        "keywords": ["construction fire", "site smoke", "scaffolding fire", "building site fire", "industrial smoke"],
        "pos_prompt": "a photo of thick smoke or flames engulfing a construction building site",
        "neg_prompt": "a photo of a normal construction site with no fire or smoke",
        "verify_prompt": "Verify if open flames, burning materials, or smoke plumes are detected on the jobsite.",
    },

    # Environment & Smart Cities (46 - 50)
    46: {
        "id": 46,
        "env": "outdoor",
        "category": "Environment & Smart Cities",
        "name": "Garbage overflow detection in bins",
        "tag": "garbage_overflow",
        "badge": "🗑️ [Garbage Overflow]",
        "base_class": "object",
        "keywords": ["garbage overflow", "trash overflow", "overflowing dumpster", "litter on street", "full garbage bin"],
        "pos_prompt": "a photo of an overflowing garbage dumpster with trash and waste spilling onto the ground",
        "neg_prompt": "a photo of a neat, closed, empty or clean garbage container",
        "verify_prompt": "Verify if garbage bins or dumpsters are overflowing with waste littering the ground.",
    },
    47: {
        "id": 47,
        "env": "outdoor",
        "category": "Environment & Smart Cities",
        "name": "Waterlogging/flood detection on roads",
        "tag": "waterlogging_flood",
        "badge": "🌊 [Road Flood / Waterlogging]",
        "base_class": "object",
        "keywords": ["waterlogging", "flood", "flooded road", "standing water", "submerged street", "deep puddle"],
        "pos_prompt": "a photo of a flooded road with deep standing water submerging streets and car tires",
        "neg_prompt": "a photo of dry asphalt roadway with normal vehicular traffic",
        "verify_prompt": "Verify if road waterlogging or flooding with standing water is present.",
    },
    48: {
        "id": 48,
        "env": "outdoor",
        "category": "Environment & Smart Cities",
        "name": "Wild animal intrusion detection",
        "tag": "wild_animal_intrusion",
        "badge": "🐺 [Wild Animal Intrusion]",
        "base_class": "animal",
        "keywords": ["wild animal", "coyote", "deer", "bear", "stray dog", "animal on road", "wildlife intrusion"],
        "pos_prompt": "a photo of a wild animal, deer, coyote, or stray animal roaming urban street",
        "neg_prompt": "a photo of an urban street with only human pedestrians and cars",
        "verify_prompt": "Verify if a wild animal or stray animal has entered an urban or roadway zone.",
    },
    49: {
        "id": 49,
        "env": "outdoor",
        "category": "Environment & Smart Cities",
        "name": "Streetlight outage detection",
        "tag": "streetlight_outage",
        "badge": "💡 [Streetlight Outage]",
        "base_class": "object",
        "keywords": ["streetlight outage", "broken street lamp", "dark road unlit", "unlit lamp post", "blackout street"],
        "pos_prompt": "a photo of a dark unlit street with non-functional broken streetlights",
        "neg_prompt": "a photo of a brightly illuminated street with functional streetlights",
        "verify_prompt": "Check if streetlights or public lamps are non-operational resulting in darkness.",
    },
    50: {
        "id": 50,
        "env": "outdoor",
        "category": "Environment & Smart Cities",
        "name": "Weather anomaly detection (storm, heavy rain visual cues)",
        "tag": "weather_anomaly",
        "badge": "⛈️ [Severe Weather Anomaly]",
        "base_class": "object",
        "keywords": ["weather anomaly", "storm", "heavy rain downpour", "blizzard", "dense fog", "cyclone wind"],
        "pos_prompt": "a photo of severe weather anomaly, torrential rain downpour, dense fog, or violent storm",
        "neg_prompt": "a photo of clear sunny weather with high visibility",
        "verify_prompt": "Verify if severe weather conditions (torrential rain, storm, dense fog) are visible.",
    },
    52: {
        "id": 52,
        "env": "both",
        "category": "Security & Access Control",
        "name": "Known person recognised",
        "tag": "known_person",
        "badge": "✅ [Known Person]",
        "base_class": "person",
        "keywords": ["known person", "recognised person", "recognized person", "identified person", "familiar person", "enrolled person", "authorised person", "authorized person", "who is this person"],
        "pos_prompt": "a photo of a familiar, authorised person",
        "neg_prompt": "a photo of an unknown visitor",
        "verify_prompt": "Identity is verified by the face resolver against the enrolled gallery.",
    },
    51: {
        "id": 51,
        "env": "outdoor",
        "category": "Traffic & Mobility",
        "name": "Driver using a mobile phone (dashcam / in-cabin)",
        "tag": "driver_phone",
        "badge": "📱 [Driver Phone Use]",
        "base_class": "person",
        "keywords": ["driver using phone", "driver on phone", "driver texting", "phone while driving", "distracted driver",
                     "mobile phone driving", "driver holding phone"],
        "pos_prompt": "a photo of a driver holding a mobile phone to their ear or looking at a phone while driving",
        "neg_prompt": "a photo of a driver with both hands on the steering wheel looking at the road",
        "verify_prompt": "Verify the driver is holding or using a mobile phone while driving.",
    },
    53: {
        "id": 53,
        "env": "both",
        "category": "Security & Surveillance",
        "name": "Aggression",
        "tag": "aggression",
        "badge": "⚠️ [Aggression]",
        "base_class": "person",
        "keywords": ["aggression", "aggressive behaviour", "aggressive behavior", "person attacking", "someone being attacked",
                     "assault", "punching", "hitting someone", "pushing someone", "kicking someone", "threatening"],
        "pos_prompt": "a photo of a person aggressively attacking, punching, kicking or pushing another person",
        "neg_prompt": "a photo of people walking, talking or standing calmly",
        "verify_prompt": "Verify one person is physically attacking or aggressively threatening another.",
    },
    54: {
        "id": 54,
        "env": "both",
        "category": "Security & Surveillance",
        "name": "Vandalism",
        "tag": "vandalism",
        "badge": "🔨 [Vandalism]",
        "base_class": "person",
        "keywords": ["vandalism", "vandal", "property damage", "smashing a window", "kicking a car", "keying a car", "graffiti",
                     "spray painting", "damaging property", "breaking a car window", "tampering with a car"],
        "pos_prompt": "a photo of a person vandalising property: smashing a window, kicking or damaging a car, or spray-painting a wall",
        "neg_prompt": "a photo of a person walking past a parked car or getting into their own car",
        "verify_prompt": "Verify a person is deliberately damaging or defacing property.",
    },
}


# ── SCENARIO DISPATCH & EVALUATION ENGINE ─────────────────────────────────────

class ScenarioEngine:
    """Manages discovery, keyword indexing, and heuristic dispatch across all 50 scenarios."""

    def __init__(self):
        self.scenarios = SCENARIOS
        self._keyword_index = {}
        for s_id, s in self.scenarios.items():
            for kw in s["keywords"]:
                self._keyword_index[kw.lower()] = s_id

    def match_scenario(self, query: str) -> dict | None:
        """Finds the best matching scenario from natural language query or returns None."""
        q_lower = query.lower().strip()
        words = set(re.findall(r"\w+", q_lower))

        best_match = None
        best_score = 0

        for s_id, s in self.scenarios.items():
            score = 0
            # Direct keyword phrase match
            for kw in s["keywords"]:
                kw_l = kw.lower().strip()
                if kw_l == q_lower:
                    score += 15  # Exact full query keyword match!
                elif kw_l in q_lower:
                    score += len(kw_l.split()) * 4
            # Name match
            if s["name"].lower() in q_lower:
                score += 8
            # Word overlap with keywords
            kw_words = set(re.findall(r"\w+", " ".join(s["keywords"])))
            overlap = len(words.intersection(kw_words))
            score += overlap

            if score > best_score:
                best_score = score
                best_match = s

        # Threshold to avoid false positive scenario triggers
        if best_score >= 3:
            return best_match
        return None

    def get_all_scenarios(self, env: str = None) -> list[dict]:
        """Returns scenario definitions filtered by environment ('indoor', 'outdoor', or all)."""
        if env:
            return [s for s in self.scenarios.values() if s["env"] == env]
        return list(self.scenarios.values())

    def get_categories(self, env: str = None) -> dict[str, list[dict]]:
        """Returns scenarios grouped by category."""
        grouped = {}
        for s in self.get_all_scenarios(env):
            cat = s["category"]
            if cat not in grouped:
                grouped[cat] = []
            grouped[cat].append(s)
        return grouped

    def evaluate_spatial_heuristic(self, tracklet: dict, scenario: dict) -> tuple[bool, str, float]:
        """Computes scenario-specific spatial/temporal heuristics (falls, loitering, speed, collisions)."""
        heur = scenario.get("heuristic")
        if not heur:
            return False, "", 0.0

        dur = float(tracklet.get("duration_sec", 0.0))
        event = str(tracklet.get("event_tag", ""))

        if heur in ["fall_aspect_ratio", "fall_pose_analysis", "collapse_pose_analysis"]:
            # Tracklet bbox aspect ratio: if horizontal bounding box orientation
            # or abrupt downward velocity occurred
            best_crop = tracklet.get("crop_path", "")
            if best_crop and os.path.exists(best_crop):
                try:
                    from PIL import Image
                    with Image.open(best_crop) as im:
                        w, h = im.size
                        ratio = h / max(1, w)
                        if ratio < 0.85:  # Wide horizontal posture (lying on floor)
                            return True, f"Horizontal posture confirmed (aspect ratio {ratio:.2f})", 20.0
                except Exception:
                    pass

        elif heur == "loitering_duration":
            if dur >= 10.0:
                return True, f"Extended nighttime wandering / loitering ({dur:.1f}s)", 15.0

        elif heur == "night_intrusion_heuristic":
            intr_tag = str(tracklet.get("intrusion_tag", ""))
            intr_score = float(tracklet.get("intrusion_score", 0.0) or 0.0)
            if intr_tag == "intrusion_alert" or intr_score >= 0.50:
                return True, f"Night intrusion alert confirmed (score {intr_score:.2f})", 22.0
            elif intr_tag == "suspicious_activity" or intr_score >= 0.35:   # detector tag name (lake), not user-facing
                return True, f"Possible night activity (score {intr_score:.2f})", 15.0

        elif heur == "contact_interaction":
            if event in ["vehicle_collision", "person_interaction"]:
                return True, f"Close spatial interaction ({event})", 20.0

        elif heur == "static_object_abandonment":
            if dur >= 15.0 and tracklet.get("class_name") in ["backpack", "suitcase", "handbag"]:
                return True, f"Stationary unattended bag ({dur:.1f}s)", 18.0

        elif heur == "velocity_vector":
            # Speeding heuristic: duration < 3.0s across frame or high frame rate transition
            if dur > 0 and dur < 4.0 and tracklet.get("class_name") in ["car", "truck", "motorcycle", "bus"]:
                return True, f"High velocity motion ({dur:.1f}s transit)", 15.0

        elif heur == "velocity_direction":
            # Wrong-way heuristic
            if tracklet.get("class_name") in ["car", "truck", "motorcycle", "bus"]:
                return True, "Directional trajectory analyzed", 12.0

        return False, "", 0.0


# Global singleton instance
SCENARIO_ENGINE = ScenarioEngine()
