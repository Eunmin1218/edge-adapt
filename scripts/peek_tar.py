"""tar 안 앞쪽 파일 이름만 몇 개 보여 준다(전체를 읽지 않음). 사용: python scripts/peek_tar.py <img.tar> [개수]"""
import sys, tarfile
n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
with tarfile.open(sys.argv[1], "r|*") as tf:
    for i, m in enumerate(tf):
        print(("파일" if m.isfile() else "기타"), m.name)
        if i + 1 >= n: break
