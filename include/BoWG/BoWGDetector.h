/**
 * File: BoWGDetector.h
 * Date: August 2024
 * Author: Xiang Fei
 * Description: A loop closure detector using BoWG, an example usage is shown in demo.cpp 
 * When you want to integrate BoWG into other SLAM systems
 * I strongly recommend you to read this file
 *
 */

#ifndef __BOWG_DETECTOR__
#define __BOWG_DETECTOR__

#include <iostream>
#include "BoWGDatabase.h"
#include "DBoW2.h"
#include "GeometicUtils.h"
#include "Parameters.h"
#include <opencv2/features2d.hpp>
#include <chrono>
#include <fstream>
#include <thread>

namespace BoWG {

class BoWGDetector 
{
public:
    /**
    * Constructor of BoWGDetector
    */
    BoWGDetector(void);

    BoWGDetector(bool use_gui = false, int delay_ms = 0);

    /**
    * Destructor of BoWGDetector
    */
    ~BoWGDetector(void);
    
    // Used to record the result after each query
    void updateRowVector(std::vector<int>& row_vec, const std::vector<int>& indices);
    
    // process each image, and detect loop closure
    void image_detect(cv::Mat image, bool is_query, int size, std::vector<int> &cor_row);

    // Used to generate the final result matrix
    void saveResults(const std::string& filename, const std::vector<std::vector<int>>& res_matrix);

    // For GUI Visualization
    void initializeGUI();
    void updateGUI(const cv::Mat& current_frame, 
                  const std::vector<cv::KeyPoint>& keypoints,
                  const std::vector<cv::KeyPoint>& wg_keypoints,
                  const cv::Mat& loop_frame = cv::Mat(), 
                  const std::vector<cv::KeyPoint>& loop_keypoints = std::vector<cv::KeyPoint>(),
                  const std::vector<cv::KeyPoint>& loop_wg_keypoints = std::vector<cv::KeyPoint>(),
                  int loop_frame_id = -1);
    void drawFeatures(cv::Mat& image, const std::vector<cv::KeyPoint>& keypoints, const std::vector<cv::KeyPoint>& wg_keypoints);

    // Pause/Resume functionality
    void togglePause() { is_paused = !is_paused; }
    bool isPaused() const { return is_paused; }
    void waitIfPaused();

    BriefDatabase db;
    BriefVocabulary *voc;
    BoWG::BoWGDatabase db_wg;
    std::map<BoWG::ItemID, std::vector<BRIEF::bitset>> map_des;
    std::map<BoWG::ItemID, std::vector<cv::KeyPoint>> map_kpts;
    std::vector<std::vector<BRIEF::bitset>> m_image_descriptors;
    std::vector<std::vector<cv::KeyPoint>> m_image_keys;
    std::vector<std::vector<cv::KeyPoint>> m_image_wg_keys;

    // GUI variables
    cv::Mat display_image;
    const std::string main_window = "Loop Closure Detection";
    const int title_height = 30;
    const int padding = 10;
    const int border = 2;
    const int display_width = 1920;
    const int display_height = 760; // 720 + title_height + padding

    bool enable_gui;
    int frame_delay_ms;  // Delay between frames in milliseconds
    bool is_paused;      // Pause state
};

} // namespace BoWG


#endif