# Query router evaluation

thresholds: {"semantic_min": 0.68, "semantic_margin_generic": 0.11, "semantic_margin_second": 0.07}

| split | stage | queries routed correctly | wrongly routed | missed (-> lake search) | generic queries wrongly routed |
|---|---|---|---|---|---|
| dev | lexical only | 112/140 | 0 | 28 | 1/80 |
| dev | lexical + semantic | 130/140 | 0 | 10 | 2/80 |
| test | lexical only | 36/80 | 1 | 43 | 1/40 |
| test | lexical + semantic | 57/80 | 1 | 22 | 1/40 |

Errors on the TEST split:
- `an unfamiliar face at the door`: expected 3, got None
- `someone who doesn't belong here`: expected 3, got None
- `trespasser identity unknown`: expected 3, got None
- `the people it recognises`: expected 52, got None
- `registered residents`: expected 52, got None
- `show me people from the gallery`: expected 52, got None
- `faces matched to enrolled people`: expected 52, got None
- `family members seen`: expected 52, got None
- `enrolled faces`: expected 52, got None
- `list all the people seen`: expected identity_all, got None
- `who showed up`: expected identity_all, got None
- `all individuals appearing`: expected identity_all, got None
- `he tumbled to the ground`: expected 6, got None
- `a worker slipping on the floor`: expected 6, got None
- `patient fell out of bed`: expected 6, got None
- `man lying motionless on the ground`: expected 6, got None
- `puppies playing`: expected 17, got None
- `a scrap`: expected 30, got None
- `pushed to the ground by another person`: expected 53, got None
- `punching someone`: expected 53, got 30
- `someone defacing a wall`: expected 54, got None
- `tagging a building with paint`: expected 54, got None
- `a man damaging a parked vehicle`: expected 54, got None
- `a person on a scooter`: expected None, got 27
