#pragma once
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
#include <opencv2/imgproc.hpp>
#include <stdexcept>
// One synchronous decoder per camera. Grayscale storage is borrowed until the next read.
class Decoder {
  AVCodecContext *decoder = nullptr;
  AVFormatContext *container = nullptr;
  AVFrame *frame = nullptr;
  AVPacket *packet = nullptr;
  bool draining = false;

public:
  Decoder() = default;
  Decoder(const Decoder &) = delete;
  Decoder &operator=(const Decoder &) = delete;
  ~Decoder() {
    av_packet_free(&packet);
    av_frame_free(&frame);
    avcodec_free_context(&decoder);
    avformat_close_input(&container);
  }
  void open(const std::string &name) {
    if (avformat_open_input(&container, name.c_str(), nullptr, nullptr) < 0 ||
        avformat_find_stream_info(container, nullptr) < 0 || container->nb_streams != 1)
      throw std::runtime_error("Expected a single FFV1 stream");
    auto params = container->streams[0]->codecpar;
    auto codec = avcodec_find_decoder(AV_CODEC_ID_FFV1);
    if (!codec || params->codec_id != AV_CODEC_ID_FFV1)
      throw std::runtime_error("Expected FFV1");
    decoder = avcodec_alloc_context3(codec);
    frame = av_frame_alloc();
    packet = av_packet_alloc();
    if (!frame || !packet || !decoder || avcodec_parameters_to_context(decoder, params) < 0)
      throw std::runtime_error("Decoder allocation failed");
    decoder->thread_count = 1;
    if (avcodec_open2(decoder, codec, nullptr) < 0)
      throw std::runtime_error("Cannot open FFV1");
  }
  bool read(cv::Mat &gray, cv::Mat *bgr = nullptr) {
    for (;;) {
      int ret = avcodec_receive_frame(decoder, frame);
      if (ret == AVERROR_EOF)
        return false;
      if (ret == 0) {
        if (frame->format == AV_PIX_FMT_BGRA && frame->linesize[0] >= frame->width * 4) {
          cv::Mat image(frame->height, frame->width, CV_8UC4, frame->data[0], frame->linesize[0]);
          cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
          if (bgr)
            cv::cvtColor(image, *bgr, cv::COLOR_BGRA2BGR);
          return true;
        }
        if (bgr)
          bgr->release();
        if (frame->format != AV_PIX_FMT_GRAY8 || frame->linesize[0] < frame->width)
          throw std::runtime_error("Expected gray8 or BGRA");
        gray = cv::Mat(frame->height, frame->width, CV_8U, frame->data[0], frame->linesize[0]);
        return true;
      }
      if (ret != AVERROR(EAGAIN) || draining)
        throw std::runtime_error("Bad FFV1 frame");
      ret = av_read_frame(container, packet);
      draining = ret == AVERROR_EOF;
      if (!draining && ret < 0)
        throw std::runtime_error("Video read error");
      ret = avcodec_send_packet(decoder, draining ? nullptr : packet);
      av_packet_unref(packet);
      if (ret < 0)
        throw std::runtime_error("Bad video packet");
    }
  }
};
