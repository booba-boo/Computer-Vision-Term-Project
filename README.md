# Computer Vision Term Project

[Project Report](report/Computer_Vision_Term_Project.pdf)

스마트폰으로 찍은 두 영상에서 파노라마를 만들었다. [Set 1](data/set1.MOV)은 제자리에서 카메라를 돌리며, [Set 2](data/set2.MOV)는 옆으로 걸으며 촬영했다.

![Set 1에서 15프레임 간격으로 추출한 44장을 이어 붙인 파노라마](results/E8/pano_every15_ref_middle.jpg)

Set 1에서 15프레임 간격으로 뽑은 44장을 이어 붙인 결과 (E8)

## Usage

Python 3.11 기준. 실행에 필요한 프레임은 `data/`에 있다.

```bash
python -m pip install -r requirements.txt
python run.py
```

기본 입력은 `data/set1_frames/`의 4장이다. [파노라마](results/panorama/panorama.jpg), [매칭 결과](results/panorama/stats.csv), [설정과 변환 행렬](results/panorama/stats.json)은 `results/panorama/`에 저장된다.

Set 1에서 15프레임 간격으로 44장을 쓰려면 5프레임마다 추출한 이미지에서 3장마다 한 장씩 고른다.

```bash
python run.py --frames data/set1_every5 --step 3 --out results_15
```

## Experiments

여러 실험은 쉼표로 구분한다.

```bash
python run.py --exp E3
python run.py --exp E1a,E2,E4
python run.py --exp all
```

| 실험 | 비교 항목 | 결과 |
|---|---|---|
| E1a | 축소 배율별 Harris와 SIFT detector의 정답 매칭 수 (SIFT descriptor 고정) | [통계](results/E1a/stats.csv) / [그래프](figures/e1a_sweep.pdf) |
| E1b | SIFT 옵션별 축소 및 회전 영상의 매칭 정확도 | [통계](results/E1b/stats.csv) / [그래프](figures/e1b_cumulative.pdf) |
| E2 | Ratio test 임계값에 따른 inlier 비율과 RANSAC 반복 횟수 | [요약](results/E2/summary.csv) |
| E3 | 좌표 정규화와 homography 재추정에 따른 checkpoint 오차 | [요약](results/E3/summary.csv) / [점별 오차](figures/e3_checkpoints_pair12.png) |
| E4 | RANSAC 반복 횟수와 거리 임계값에 따른 inlier 수와 분산 | [요약](results/E4/summary.csv) |
| E5 | 워핑 방향과 보간 방식별 hole 수 | [통계](results/E5/stats.csv) / [확대 사진](figures/e5_far_frame_overview.png) |
| E6 | blending 폭에 따른 경계선과 잔상 | [통계](results/E6/stats.csv) / [확대 사진](figures/e6_seam_zoom.png) |
| E7 | 프레임 간격에 따른 inlier 수와 누적 오차 | [통계](results/E7/stats.csv) |
| E8 | reference frame에 따른 양 끝 프레임의 면적 변화와 캔버스 크기 | [통계](results/E8/stats.csv) / [파노라마 비교](results/E8/e8_compare.png) |
| E9 | 옆으로 이동하며 촬영한 Set 2의 정합 오차 | [통계](results/E9/stats.csv) / [오차 분포](figures/e9_residuals_01.png) / [파노라마](results/E9/pano_set2.jpg) |
| `crosscheck` | homography와 워핑 결과를 OpenCV와 비교 | [통계](results/crosscheck/stats.csv) |

### SIFT Baseline vs. All Options

Set 1의 E3 실험에서 [기본 설정](results/E3/summary.csv)과 [SIFT 옵션 11개를 모두 켠 설정](results_improved/E3/summary.csv)을 비교했다. 좌표 정규화와 homography 재추정을 적용한 경우, 프레임 쌍당 평균 inlier 수는 109개에서 1,084개로 늘었지만 평균 checkpoint 오차도 7.65 px에서 9.69 px로 커졌다.

```bash
python run.py --improve all --out results_improved
python run.py --exp E3 --improve all --out results_improved
```

[기본 파노라마](results/panorama/panorama.jpg) / [SIFT 옵션을 모두 적용한 파노라마](results_improved/panorama/panorama.jpg)

## Data and Tools

Set 1의 [기본 추출 결과](data/set1_frames/summary.json)는 4장이다. E7과 E8에서는 [5프레임마다 추출한 130장](data/set1_every5/summary.json)에서 필요한 프레임을 골랐다.

Set 2는 [기본 추출 조건](data/set2_frames/summary.json)에서 2장만 남아 E9에는 [165프레임 간격으로 뽑은 5장](data/set2_every165/summary.json)을 썼다.

<details>
<summary>Frame Extraction</summary>

기존 출력 폴더의 `frame_*.jpg`와 `frame_*.png`는 추출 전에 삭제된다.

```bash
python extract_frames.py data/set1.MOV -o data/set1_frames
python extract_frames.py data/set1.MOV --every 5 -o data/set1_every5
python extract_frames.py data/set2.MOV --set 2 -o data/set2_frames
python extract_frames.py data/set2.MOV --set 2 --every 165 -o data/set2_every165
python extract_frames.py data/set2.MOV --set 2 --every 15 -o data/set2_every15
```

</details>

<details>
<summary>Checkpoint Annotation</summary>

[Set 1](data/checkpoints_set1.json)과 [Set 2](data/checkpoints_set2.json) 모두 인접한 프레임 쌍마다 checkpoint 5개를 직접 표시했다.

```bash
python tools/mark_checkpoints.py data/set1_frames -o data/checkpoints_set1.json
python tools/mark_checkpoints.py data/set2_every165 -o data/checkpoints_set2.json
```

</details>

<details>
<summary>Additional Experiments and Figures</summary>

```bash
python tools/e1a_extra_frames.py
python tools/make_figures.py

python run.py --exp E1a --e1a-factors 1.25,1.5,1.75,2,2.5,3,4
python run.py --exp E1b-replot
```

E1b의 중복 매칭 제거 결과와 E4의 inlier 분포는 터미널에 출력된다.

```bash
python tools/e1b_dedup_check.py data/set1_frames/frame_001.jpg
python tools/e4_inlier_spread.py data/set1_frames
```

</details>

## Implementation

[파노라마 생성](panorama/pipeline.py) / [실험 코드](panorama/experiments.py)

SIFT detector와 descriptor는 NumPy로 구현했다. Ratio test 임계값은 0.75, RANSAC 반복 횟수는 1,000회, inlier 기준은 3 px로 설정했다.

가운데 프레임을 reference frame으로 정하고 inverse warping과 bilinear interpolation을 적용했다. 각 행에서 두 영상이 겹치는 구간의 중앙에 폭 50 px의 blending 영역을 뒀다.
