import os
import subprocess

# ================= 配置 =================
VIDEO_FOLDER = "./videos"  # 你的视频文件夹
AUDIO_OUTPUT = "./audios"               # 音频输出目录
FORMAT = "mp3"                          # 输出格式：mp3 / wav / m4a
# ========================================

# 创建输出目录
os.makedirs(AUDIO_OUTPUT, exist_ok=True)

# 支持的视频格式SS
VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.flv', '.webm', '.m4v')

# 遍历所有视频
video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith(VIDEO_EXTS)]

print(f"📂 找到 {len(video_files)} 个视频文件")

count = 0
for video in video_files:
    video_path = os.path.join(VIDEO_FOLDER, video)
    
    # 生成音频文件名
    audio_name = os.path.splitext(video)[0] + f".{FORMAT}"
    audio_path = os.path.join(AUDIO_OUTPUT, audio_name)
    
    # 跳过已提取的
    if os.path.exists(audio_path):
        print(f"✅ 已存在，跳过：{audio_name}")
        continue

    print(f"🎵 正在提取：{video}")

    # ffmpeg 提取音频（无声速、无画质损失，最快）
    command = [
        'ffmpeg',
        '-i', video_path,
        '-vn', '-acodec', 'libmp3lame', '-q:a', '2',
        '-y', audio_path
    ]

    try:
        subprocess.run(command, check=True, capture_output=True)
        count += 1
    except Exception as e:
        print(f"❌ 处理失败：{video}，错误：{str(e)}")

print(f"\n🎉 全部完成！成功提取 {count} 个音频")
print(f"📁 音频保存在：{os.path.abspath(AUDIO_OUTPUT)}")