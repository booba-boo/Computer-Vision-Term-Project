# u 마지막 클릭 취소
# n 다음 프레임 쌍
# s 저장
# q 종료

import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

N_POINTS = 5
COLORS = ["red", "lime", "cyan", "yellow", "magenta", "orange", "white"]


def main():
    ap = argparse.ArgumentParser(description="좌우 영상의 checkpoint 5쌍 지정")
    ap.add_argument("frames", help="프레임 폴더")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--pairs", default=None, help="프레임 쌍 목록 (예: 0-1,2-3)")
    ap.add_argument("--files", nargs=2, default=None, help="E7에서 비교할 프레임 두 장")
    ap.add_argument(
        "--src-keys", action="store_true", help="--files 지정 시 원본 프레임 번호로 저장"
    )
    a = ap.parse_args()

    files = sorted(
        glob.glob(os.path.join(a.frames, "frame_*.jpg")) + glob.glob(os.path.join(a.frames, "frame_*.png"))
    )

    # 다시 찍지 않은 쌍의 좌표 유지
    data = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            data = json.load(f)

    jobs = []
    if a.files:
        fa, fb = (os.path.join(a.frames, f) for f in a.files)
        if a.src_keys:
            with open(os.path.join(a.frames, "summary.json")) as f:
                src = {s["file"]: s["src_frame"] for s in json.load(f)["saved"]}
            key = f"{src[os.path.basename(fa)]}-{src[os.path.basename(fb)]}"
        else:
            key = f"{files.index(fa)}-{files.index(fb)}"
        jobs.append((key, fa, fb))
    else:
        wanted = a.pairs.split(",") if a.pairs else [f"{i}-{i + 1}" for i in range(len(files) - 1)]
        for key in wanted:
            i, j = (int(t) for t in key.split("-"))
            jobs.append((key, files[i], files[j]))

    def save():
        with open(a.out, "w") as f:
            json.dump(data, f, indent=1)
        print(f"saved {a.out}: {', '.join(f'{k} ({len(v)} pts)' for k, v in data.items())}")

    for key, fa, fb in jobs:
        A, B = mpimg.imread(fa), mpimg.imread(fb)

        pts = []

        # 오른쪽 점을 찍기 전까지 왼쪽 좌표 보관
        pending = []
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(18, 6))
        axa.imshow(A)
        axb.imshow(B)
        axa.set_title(f"{os.path.basename(fa)}  (click here first)")
        axb.set_title(f"{os.path.basename(fb)}  (then the same spot here)")
        artists = []
        state = {"quit": False}

        def redraw():
            for art in artists:
                art.remove()
            artists.clear()
            for k, (x, y, xp, yp) in enumerate(pts):
                c = COLORS[k % len(COLORS)]
                artists.extend(axa.plot(x, y, "+", color=c, ms=16, mew=2))
                artists.append(axa.text(x + 6, y - 6, str(k + 1), color=c, fontsize=12, weight="bold"))
                artists.extend(axb.plot(xp, yp, "+", color=c, ms=16, mew=2))
                artists.append(axb.text(xp + 6, yp - 6, str(k + 1), color=c, fontsize=12, weight="bold"))
            if pending:
                artists.extend(axa.plot(pending[0][0], pending[0][1], "o", mfc="none", mec="white", ms=14))
            fig.suptitle(
                f"pair {key}: {len(pts)}/{N_POINTS} points"
                + ("   [n] next pair" if len(pts) >= N_POINTS else "")
            )
            fig.canvas.draw_idle()

        def on_click(ev):
            if fig.canvas.toolbar is not None and fig.canvas.toolbar.mode:
                return
            if ev.button != 1 or ev.xdata is None or len(pts) >= N_POINTS:
                return
            if ev.inaxes is axa and not pending:
                pending.append([ev.xdata, ev.ydata])
            elif ev.inaxes is axb and pending:
                x, y = pending.pop()
                pts.append([round(x, 1), round(y, 1), round(ev.xdata, 1), round(ev.ydata, 1)])
                print(f"  {key} #{len(pts)}: ({x:.1f}, {y:.1f}) -> ({ev.xdata:.1f}, {ev.ydata:.1f})")
            redraw()

        def on_key(ev):
            if ev.key == "u":
                if pending:
                    pending.clear()
                elif pts:
                    pts.pop()
                redraw()
            elif ev.key == "n" and len(pts) >= N_POINTS:
                plt.close(fig)
            elif ev.key == "s":
                data[key] = pts
                save()
            elif ev.key == "q":
                state["quit"] = True
                plt.close(fig)

        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        redraw()
        plt.show()
        if len(pts) >= N_POINTS:
            data[key] = pts
        elif pts:
            print(f"  pair {key}: only {len(pts)} points, not saved")
        save()
        if state["quit"]:
            break


if __name__ == "__main__":
    main()
