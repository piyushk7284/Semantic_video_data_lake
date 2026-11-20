# Search eval

730 queries, k=10, min_relevance=50.0, splits=dev,test

| metric | value |
|---|---|
| p_at_1 | 0.060 |
| p_at_5 | 0.057 |
| p_at_k | 0.056 |
| recall | 0.085 |
| fragmentation_mean | 1.077 |
| fragmentation_median | 1.000 |
| latency_ms_p50 | 15.869 |
| latency_ms_p95 | 78.547 |
| peak_rss_mb | 1794 |

## Report splits (headline = non-coarse queries whose target is an indexable lake class)

| group | n | p_at_1 | p_at_5 | p_at_k | recall |
|---|---|---|---|---|---|
| headline: non-coarse + lake-class target | 254 | 0.150 | 0.139 | 0.139 | 0.220 |
| all queries (old definition) | 730 | 0.060 | 0.057 | 0.056 | 0.085 |
|   non-coarse + lake-class: UCA/NL | 245 | 0.122 | 0.111 | 0.111 | 0.196 |
|   non-coarse + lake-class: template | 9 | 0.889 | 0.889 | 0.889 | 0.889 |
| coarse + lake-class target | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| target not an indexable lake class (fall / text-only) | 473 | 0.006 | 0.006 | 0.006 | 0.006 |
|   of which fall | 446 | 0.002 | 0.002 | 0.002 | 0.002 |
|   of which text-only | 27 | 0.074 | 0.074 | 0.074 | 0.074 |

Clip durations (s): n=436, p10=1.800, p25=4.550, p50=14.000, p75=34.400, p90=108.600, share_lt_short=0.103, share_zero=0.002, short=2.000

Display durations after pad/min-length (s): n=436, p10=4.300, p25=7.050, p50=16.500, p75=36.900, p90=111.100, share_lt_short=0.000, share_zero=0.000, short=2.000

## Per query

| video | query | n_results | p_at_1 | p_at_5 | recall | frag_mean |
|---|---|---|---|---|---|---|
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | A white car drove to the house and stopped. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | A yellow-haired white man got out of the car, | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man came straight to the door. | 8 | 0.000 | 0.200 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man opened the outer door. | 8 | 0.000 | 0.200 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man kept twisting and prying the inner door | 7 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man finally pried open the door and entered the house. | 8 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man came out of the house, carrying a bag full of things. | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | Run over and put it in the car, then return to the house again. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man came out again, holding a large roll of things in his left hand and a TV set in his right hand, and put them in the car. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man returned to the house again. | 7 | 0.000 | 0.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man ran out of the room with a large bag of things, some of which were still connected to wires and dragged to the ground. | 2 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man put the things in the car and returned to the house again. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man ran out of the room holding a box. | 6 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man put the box in the car. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary076_x264.mp4 | The man got into the car and quickly drove away from the scene. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | A black car drove up to the house and stopped. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | An African-American man wearing white clothing and a baseball cap got out of the car. | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man turned to the trunk of the car and wanted to open the trunk, but stopped again. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man is hiding behind the car, | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | Look around and observe. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man squatted behind the trunk to hide. | 6 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man then opened the trunk, | 6 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man closed it immediately. | 6 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man went around to the back door of the car and talked to the people inside. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man then returned to the back of the trunk. | 6 | 1.000 | 0.200 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man ducked and ducked. | 6 | 0.000 | 0.200 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | The man left the trunk and entered the car. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | Two men in white got out of the car, and one of them ran towards the door. | 2 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | Another person opened the trunk, and there were several men in white hiding in the trunk. | 4 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | A total of five people gathered around the door and cooperated to pry it open. | 6 | 1.000 | 0.200 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | Five people got into the house one after another. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Burglary079_x264.mp4 | Five people came out of the door one after another, got into the car and drove away. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| demo_dataset/occupancy_retail__wikimedia_1.mp4 | a person walking | 3 | 1.000 | 1.000 | 1.000 | 3.000 |
| demo_dataset/protest_rally__wikimedia_1.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo_dataset/protest_rally__wikimedia_2.mp4 | a person walking | 2 | 1.000 | 1.000 | 1.000 | 2.000 |
| eval_data/mot15/PETS09-S2L1.mp4 | a person walking | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/mot15/TUD-Stadtmitte.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot15/TUD-Campus.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot15/ADL-Rundle-6.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot15/ADL-Rundle-8.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot15/Venice-2.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot17/MOT17-02.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot17/MOT17-04.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/mot17/MOT17-09.mp4 | a person walking | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A man in white clothes is walking with a bag. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A man in white walked from a white car to a roadside shop. | 4 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A man in red clothes passed by carrying a bag of things. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A man all in black passed by carrying a black bag. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A white car stopped on the side of the road. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A man got out of the white car and walked to the shop on the roadside. | 4 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A man in black passed by. | 6 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | After a burst of white light, a large amount of dust and debris appeared on the screen, and there was a white light in the distance. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | Many people walking around in the dust. | 6 | 1.000 | 0.800 | 1.000 | 5.000 |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A car leaves. | 5 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion007_x264.mp4 | A car passed by. | 5 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion008_x264.mp4 | There are many vehicles driving on the road. | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion008_x264.mp4 | A car exploded, a large amount of dust and smoke spread, and the screen shook and flickered. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion010_x264.mp4 | An explosion occurred in the distance, accompanied by a large amount of smoke and fire. | 1 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion010_x264.mp4 | There is a fire in the distance with a lot of smoke. | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion011_x264.mp4 | A large number of vehicles and pedestrians are driving and moving. | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion011_x264.mp4 | A person on the back seat of a motorcycle threw a white object towards a bus and left. | 4 | 1.000 | 0.250 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion011_x264.mp4 | The white thing emits a lot of white smoke after hitting the bus. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | A tanker truck drove into the gas station, and next to it was a man in white with a red hat. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| test_dataset/06_explosions/Explosion013_x264.mp4 | A man in red got off the tanker and looked at it before returning to the tanker. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The oil tanker reversed and then drove forward for a distance and stopped. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The man in red got out of the car and left. | 2 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The man in white got on top of the oil tanker. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | The oil tanker suddenly caught fire. The man in white fell out of the car with fire on his body and rolled on the ground. | 0 | 0.000 | 0.000 | 0.000 | - |
| test_dataset/06_explosions/Explosion013_x264.mp4 | A pipe sprayed fire several times. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion016_x264.mp4 | An explosion occurred in the distant building, and white smoke came out after a burst of fire. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | A man in white rode a motorcycle and parked next to a gas pump. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | Two men in white passed by on a motorcycle. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | A man in black left on a motorcycle. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | Many cars passed by on the road. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | A man in white walked to the gas pump. | 3 | 0.000 | 0.333 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | A man in white rode a motorcycle and parked next to the gas pump. | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | A man in black rode a motorcycle and left with a person sitting on the back. | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | The motorcycle caught fire while refueling. People around dispersed, and the man in white tried to put out the fire. | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | Two people ran over. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion017_x264.mp4 | A man in red came over with a basin of water to put out the fire. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion020_x264.mp4 | A man stood next to a black car and communicated with another man. There were a lot of sparks in his pocket, and then the thing fell to the ground. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion020_x264.mp4 | A man walked over and stamped out the things on the ground. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion020_x264.mp4 | The man talking ran to the man's side to help put out the fire on his clothes. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion020_x264.mp4 | A man wearing a hat walked over and looked at the things on the ground before leaving. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion020_x264.mp4 | A man in black walked over and stepped on the things on the ground a few times before kicking them away. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion021_x264.mp4 | There was a sudden explosion at the gas station. After a burst of white light and sparks, many things fell from above. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion022_x264.mp4 | In a room with many machines, a man squatted behind a door. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion022_x264.mp4 | The man stood up and squatted down again. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion022_x264.mp4 | A man wearing an orange hat walked behind the squatting man with something in his hand. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion022_x264.mp4 | The two exchanged positions. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion022_x264.mp4 | Leave alone. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion022_x264.mp4 | The machine exploded, emitting a large amount of sparks and smoke. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion025_x264.mp4 | An explosion occurred in the distance, and a large amount of thick smoke floated away after a burst of fire. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion027_x264.mp4 | A man is sitting, and another man is sitting on the chair next to him. | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion027_x264.mp4 | The mobile phone in the man's hand caught fire and smoked. The man threw the mobile phone to the ground. The other man ran away and the trash can was hit. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion027_x264.mp4 | The man looked at his hand, then stamped out the fire on the ground, and then shook his hand. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion027_x264.mp4 | There was smoke on the ground. The man stepped on it, then took off his coat, and the other man returned. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion028_x264.mp4 | There are many cars parked on the roadside and many people walking on the roadside. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion028_x264.mp4 | An explosion occurred in a distant building and produced smoke, and the glass of the building next to it was shaken. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion028_x264.mp4 | Many people moved away from the explosion site one after another. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | A black car is coming from the right. It is parked to the right of the yellow pillar. Next to the yellow pillar is the oil storage tank of the gas station. | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | A yellow-haired woman wearing a blue top opened the door of the black car. The woman walked to the yellow pillar, and a white car passed in front of the black car from left to right. | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman operates the machine at the gas station | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman walked to the black car and unscrewed the gas nozzle on the car | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman picked up the oil gun on the oil storage tank, and then she pressed the machine at the gas station several times | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman walked to the side of the black car and put the oil gun into the car's fuel port. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman got into the driver's seat of the car | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman touched the oil gun, and the oil gun suddenly exploded and caught fire. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman took the oil gun out of the car. The fire intensity decreased, but there was still a flame at the mouth of the oil gun. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Explosion029_x264.mp4 | The yellow-haired woman threw the oil gun on the ground, and there was a flame at the muzzle of the oil gun. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS4.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS4.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS4.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS4.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS4.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS5.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS5.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS5.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS5.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS5.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS6.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS6.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS6.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS6.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS6.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS7.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS7.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS7.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS7.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS7.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS8.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS8.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS8.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS8.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS8.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallBackwardsS9.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallForwardS9.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallLeftS9.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallRightS9.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/caucafall/FallSittingS9.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| demo_dataset/fall_staged__gmdcsa24_1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| demo_dataset/fall_staged__gmdcsa24_2.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| demo_dataset/fall_staged__gmdcsa24_3.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_01.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_02.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_03.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_04.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_05.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_06.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_07.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_08.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_09.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_11.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_12.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_13.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_14.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_15.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_1_Fall_16.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_01.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_02.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_04.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_05.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_06.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_07.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_08.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_09.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_11.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_12.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_13.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_14.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_15.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_16.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_17.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_18.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_19.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_20.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_21.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_22.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_23.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_24.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_2_Fall_25.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_01.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_02.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_03.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_04.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_05.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_06.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_07.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_08.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_09.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_11.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_12.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_13.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_14.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_15.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_16.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_17.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_18.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_19.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_20.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_3_Fall_21.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_01.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_02.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_03.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_04.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_05.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_06.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_07.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_08.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_09.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_10.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_11.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_12.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_13.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_14.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_15.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_16.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/gmdcsa24/Subject_4_Fall_17.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_001.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_012.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_028.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_045.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_047.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_050.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_053.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_061.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_069.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_073.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_094.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_096.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_115.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_117.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_119.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_122.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_131.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_132.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_133.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_134.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_143.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_145.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_146.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_154.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_160.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_ch_175.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_002.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_004.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_010.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_014.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_020.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_021.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_022.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_036.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_042.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_046.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_054.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_063.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_076.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_081.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_084.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_098.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_101.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_102.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_105.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_117.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_128.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_132.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_134.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_136.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_141.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_142.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_143.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_165.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_171.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_178.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_179.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_196.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_el_197.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_014.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_021.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_026.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_035.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_043.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_060.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_071.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_089.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_117.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_128.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_130.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_139.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_146.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_152.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_153.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_154.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_157.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_167.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_171.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_mi_176.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_001.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_009.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_027.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_057.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_060.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_062.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_064.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_082.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_085.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_097.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_115.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_144.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_156.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_161.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_te_174.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_002.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_018.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_028.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_029.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_036.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_037.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_045.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_073.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_090.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_111.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_134.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_137.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_138.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_147.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_151.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_160.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_161.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_to_184.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_001.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_011.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_030.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_054.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_057.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_065.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_080.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_085.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_087.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_090.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_097.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_100.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_101.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_102.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_103.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_113.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_124.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_140.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_144.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_145.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_153.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_179.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fall_fall_yo_196.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_005.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_010.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_050.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_059.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_063.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_075.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_099.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_113.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_124.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_140.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_151.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_155.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_161.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_176.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_193.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_ch_199.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_008.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_018.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_027.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_031.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_032.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_035.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_036.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_037.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_052.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_088.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_095.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_096.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_120.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_126.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_127.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_129.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_145.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_165.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_167.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_188.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_195.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_el_200.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_008.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_023.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_032.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_056.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_057.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_067.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_072.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_086.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_088.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_098.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_116.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_121.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_135.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_136.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_180.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_183.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_mi_193.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_001.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_005.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_008.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_009.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_029.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_033.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_038.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_041.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_043.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_044.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_053.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_055.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_072.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_085.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_092.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_103.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_106.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_118.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_122.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_134.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_145.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_146.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_164.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_172.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_te_177.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_005.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_028.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_057.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_059.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_061.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_076.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_108.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_116.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_127.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_134.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_143.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_148.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_152.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_153.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_186.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_to_200.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_020.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_030.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_036.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_059.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_068.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_085.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_086.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_088.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_093.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_101.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_104.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_115.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_117.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_119.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_137.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_142.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_152.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_157.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/omnifall_syn/fallen_fallen_yo_179.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-01-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-02-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-03-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-04-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-05-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-06-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-07-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-08-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-09-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-10-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-11-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-12-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-13-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-14-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-15-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-16-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-17-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-18-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-19-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-20-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-21-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-22-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-23-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-24-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-25-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-26-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-27-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-28-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-29-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-30-cam0.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-01-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-02-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-03-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-04-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-05-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-06-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-07-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-08-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-09-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-10-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-11-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-12-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-13-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-14-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-15-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-16-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-17-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-18-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-19-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-20-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-21-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-22-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-23-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-24-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-25-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-26-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-27-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-28-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-29-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/urfall/fall-30-cam1.mp4 | a person falling | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | A man in black entered a house from the gate | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | A man in black walked by the side of the road | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man was pacing nearby, looking around | 3 | 0.000 | 0.000 | 0.000 | 2.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man came to a Christmas tree in the right corner of the house | 3 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man took out a lighter and tried to light the Christmas tree but it did not light up. | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man rummaged for something on a nearby white shelf and put it on the Christmas tree | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man walked down and tried to light a piece of paper but failed to light it. | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man returned to the Christmas tree and continued to light the Christmas tree and successfully lit it. | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The man left the room through the door he came in from | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The Christmas tree kept burning and began to emit thick smoke. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The burning Christmas tree fell to the ground | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson022_x264.mp4 | The Christmas tree continues to burn, and thicker smoke comes out | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson035_x264.mp4 | A man in a hat came to a van and poured gasoline on the windshield | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson035_x264.mp4 | The man set the car on fire and caught fire himself. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Arson035_x264.mp4 | The man on fire kept running from one end to the other, but the fire never went out. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man in white walked over | 5 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man is playing with his mobile phone behind the counter | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man is sorting things in front of the counter | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | There is a man squatting against the wall in the upper left corner of the screen | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man in red walked out of the upper left corner of the screen | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The squatting man stood up and talked with the man in red | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The two people talking leave from the top of the screen | 10 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man walked in from the right side of the screen and placed a drink on the counter. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man walked behind the man who was repairing things and sat down | 10 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man got up and walked to the counter to chat with someone | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man returned to where he was and sat down | 10 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man who was sorting things stood up and communicated with others, then turned around and walked upwards | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man threw something into the blue bucket and turned back with a man in a black shirt | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man returned to the counter to talk to someone, and then left | 10 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man sitting on the ground got up, picked up the tape on the counter and sat back down | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | Man sitting on the ground using tape to bind items | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man in a blue shirt walks to the counter from above | 7 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man in blue shirt communicates with the person at the counter | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man returned to the counter and handed something to the clerk, who gave him something | 10 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man has been playing with the things in his hands | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man squatted on the ground and continued to play with the things in his hands. | 6 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man in a blue shirt appears on the screen, and the clerk picks up the drink from the floor and walks back to the counter | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man in a blue shirt looked at the two people on the ground | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man squatting on the ground stood up, handed the things to the teller, and then squatted next to the man sitting on the ground. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | A man in black appeared on the screen, rummaged in his backpack, and handed something to the man in a shirt. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man sitting on the ground got up and walked to the counter. He put the packaged goods on the counter and then turned back and sat down. | 3 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man sitting on the ground got up and walked away | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man sitting on the ground came back again | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | Another man got up and packed his things | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man who had packed his things stood up, turned around and walked upwards | 10 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | The man threw something into the blue bucket and turned back | 10 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | Two men have been squatting by the wall | 7 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_924_x264.mp4 | Two men got up and left | 10 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | Someone is walking in the dark night | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | A car drove past in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | A car drove past in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | There is an old man walking in the dark night | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | A car drove past in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | Two cars drove past in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | Two cars drove past in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | A person appears in a car in the dark night | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | Many people got out of the car in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | Three people stood in front of the car in the dark night | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_925_x264.mp4 | A car is driving in the distance | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_926_x264.mp4 | A man came over with a box | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_928_x264.mp4 | The salesperson is talking to the customer | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_928_x264.mp4 | The salesperson is packing things | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_928_x264.mp4 | The salesperson helped the old man move her chair and let her walk across the aisle | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_928_x264.mp4 | The old man took out a long black wallet-like strip from the sales counter and placed it on the table | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_928_x264.mp4 | The salesperson brought a large vase to the old man | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_928_x264.mp4 | The old man pointed to the salesperson what he wanted | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_929_x264.mp4 | Two people came to the counter to chat with the service staff to handle business | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_929_x264.mp4 | The service staff handed them the money | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_929_x264.mp4 | One of the customers took the money and walked away | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_930_x264.mp4 | Someone is walking in the distance | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_930_x264.mp4 | The fish in the tank are swimming | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_930_x264.mp4 | A man in white came into the camera | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_930_x264.mp4 | The man in white goes to the fish tank to have a look | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_930_x264.mp4 | The man in purple is on the phone | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_931_x264.mp4 | A man walking at a gas station | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_931_x264.mp4 | A large silver-gray car drove over and stopped at the refueling location. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_932_x264.mp4 | A man in green entered the store, and then a man also entered the store | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_932_x264.mp4 | A black car drove over to refuel. | 2 | 0.000 | 0.500 | 1.000 | 2.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_932_x264.mp4 | The staff climbed up the ladder to search | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_932_x264.mp4 | The staff got off the ladder and walked out of the house | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/normal/Normal_Videos_933_x264.mp4 | The man in green came in and looked for something on the shelf | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_933_x264.mp4 | The man in red is also looking for something on the shelf | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/normal/Normal_Videos_933_x264.mp4 | The man in red leaves the screen | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents121_x264.mp4 | A man in pink pants walked by | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents121_x264.mp4 | A black car was hit by a white car while passing through the alley, and a woman was also knocked to the ground. | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents121_x264.mp4 | The white car reversed and a group of people on the road held the car and held down the driver. | 2 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents121_x264.mp4 | Another group of passers-by moved the black car that was pressing on the woman who was hit and rescued the woman | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents121_x264.mp4 | A group of people took the woman who was hit away, and the people in the black car climbed in the car and talked to a group of people in the car. | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents121_x264.mp4 | A group of people lifted the overturned car and then went to the white car | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents122_x264.mp4 | A black car collided with a motorcycle while turning, and the motorcycle driver was knocked away | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents122_x264.mp4 | The driver of the black car got out of the car | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents123_x264.mp4 | When four people were crossing the road, a motorcycle going straight collided with a black car at the fork in the road, and the motorcycle was thrown out | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents123_x264.mp4 | The vehicle on the left is driving | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents123_x264.mp4 | The vehicle was moving and passers-by ran to the side | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents123_x264.mp4 | Vehicle driving | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents124_x264.mp4 | A reverse-driving motorcycle was hit by a black car at a corner | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents124_x264.mp4 | After losing control, the black car collided with a motorcycle and finally hit the guardrail. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents124_x264.mp4 | Three people got out of the black car, one of whom was holding a mobile phone | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents124_x264.mp4 | One of the three people who got off the black car ran to the side of the first motorcycle that was hit. | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents124_x264.mp4 | Vehicle traffic | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents125_x264.mp4 | A man in a black shirt and a black car passed by | 2 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents125_x264.mp4 | A black car collided with a straight black car while turning at a traffic light | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents125_x264.mp4 | Passers-by ran towards the hit car | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents125_x264.mp4 | Two cars turned left at the intersection | 3 | 0.000 | 0.333 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents125_x264.mp4 | Three cars passed sideways | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents127_x264.mp4 | A bus, three cars, and a train passed by | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents127_x264.mp4 | A man in red and a man in black crossed the road | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents127_x264.mp4 | A white car, a bus and a black car passed by | 4 | 1.000 | 0.500 | 1.000 | 2.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents127_x264.mp4 | A truck passes the railroad tracks | 4 | 1.000 | 0.250 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents127_x264.mp4 | A truck was hit by a passing train and was thrown into the cargo compartment. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents127_x264.mp4 | The train stops slowly | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents128_x264.mp4 | A white car parked on the road | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents128_x264.mp4 | A group of people were hit by a white car while walking on the road | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents128_x264.mp4 | Pedestrians ran to the side | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents128_x264.mp4 | White car drives away | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents131_x264.mp4 | At the intersection, a black car going straight collided with a black car going straight on the other road. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents131_x264.mp4 | Vehicle driving | 2 | 0.000 | 0.000 | 0.000 | 2.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents131_x264.mp4 | People ran to two cars | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents131_x264.mp4 | People come and go by the car | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents132_x264.mp4 | When a white car turned, a motorcycle rushed over and the motorcycle driver was hit on the sidewalk. | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/RoadAccidents132_x264.mp4 | The driver of the white car got out of the car and walked to the sidewalk | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents132_x264.mp4 | Vehicle traffic | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents132_x264.mp4 | A passerby walks towards two cars | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents133_x264.mp4 | A white car collided with a motorcycle while turning | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/RoadAccidents133_x264.mp4 | After the motorcycle was knocked down, the driver got up and another driver picked up the other passenger. | 2 | 1.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | Security patrolling the door | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | A man wearing a hat approaches and fights with the security guard | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The man in the hat walked away, the man inside the door resisted the door | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The man in the hat came back with a gun and tried to snatch the gun from the security guard | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The man in the hat turned back outside the door twice and ran away | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The security guard closes the door | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The security guard took out his pistol and looked outside the door | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The security guard put the pistol on his waist | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Fighting042_x264.mp4 | The security guard placed the pistol on the chair and paced | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | After the yard gate opened, a black car drove in | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | The white gate of the yard slowly closed, and a motorcycle drove to the gate of the yard, with two people sitting on the motorcycle. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | A woman got out of a black car in the courtyard, and a man in black on a motorcycle ran into the courtyard. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | The man in black and the woman in the courtyard were fighting for the bag, and both sides were pulling. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | The woman jumped up and attacked the man, then pushed the man into the grass | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | The woman jumped into the grass and beat the man who fell to the ground. | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | A man in black ran into the yard, holding a knife in his hand, and then the woman in black stood up and stepped aside. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery102_x264.mp4 | The man with the knife dragged the beaten man out of the yard, and the woman in black ran out of the screen. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | A man is walking next to the car and talking on the phone | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | A motorcycle with two men parked next to it. | 2 | 0.000 | 0.500 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | The man in blue on the back seat of the motorcycle got off the car and took out a gun and pointed it at the man on the phone. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | After the man handed the phone to the other party | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | The man in blue got on the car and the motorcycle drove away. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | Man communicating with people behind the car | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Robbery106_x264.mp4 | A man with a backpack on the opposite side enters the screen and looks around. | 2 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A white off-road vehicle reversed, and a black car drove behind the white off-road vehicle. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A black car drove past quickly and then drove away. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A man stood at the door, a woman got out of the car, and two men riding models rode over quickly. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A man got off the motorcycle and grabbed the woman's things, then dragged the woman down and ran away. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | The man looked at the woman and then ran out. The woman was lying on the ground. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A white car drove across the road and drove away. | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A woman in white clothes is running next to the woman, and a man in white clothes is standing next to the woman | 3 | 1.000 | 0.333 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting033_x264.mp4 | A man in white clothes goes to a woman in white clothes lying on the ground. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | A red SUV is driving on the road | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | The red SUV stopped in front of the zebra crossing | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | A black car is driving on the road | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | The black car is parked on the road | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | The door of the black car opened, and a person walked out onto the road | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | People on the road raised their pistols and ran forward | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | The red SUV is moving forward | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | People on the road turned around and ran to the black car | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting034_x264.mp4 | The black car drives forward | 1 | 0.000 | 0.000 | 0.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting037_x264.mp4 | A black car is parked on the road. | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting037_x264.mp4 | There was a black car passing by on a road | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting043_x264.mp4 | There was a black off-road vehicle parked in front of a store with two men in black clothes. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting043_x264.mp4 | A man in red clothes raised a gun towards the man in black clothes | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting043_x264.mp4 | A man in a black hat snatches something from a man in black clothes | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| eval_data/ucf_crime_test/abnormal/Shooting043_x264.mp4 | The man in red clothes points a gun at the man in black clothes | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | A man in a blue plaid shirt is withdrawing money, and a man in black clothes is standing next to him. | 1 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | The man in the blue plaid shirt lowered his waist to pick up something. The man in black clothes looked at the man in the plaid shirt. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | A man in a black helmet walked into the room and walked to the cash machine. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | The man in blue plaid shirt took out a gun and pointed at the man in black clothes | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | The man in the helmet shrank up. | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | Helmet man passing by | 0 | 0.000 | 0.000 | 0.000 | - |
| eval_data/ucf_crime_test/abnormal/Shooting046_x264.mp4 | The man next to him took out his gun and shot around | 0 | 0.000 | 0.000 | 0.000 | - |
