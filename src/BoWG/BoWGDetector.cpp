/**
 * File: BoWGDetector.cpp
 * Date: August 2024
 * Author: Xiang Fei
 * Description: A loop closure detector using BoWG, an example usage is shown in demo.cpp 
 * When you want to integrate BoWG into other SLAM systems
 * I strongly recommend you to read this file
 *
 */


#include "BoWGDetector.h"

namespace BoWG{

BoWGDetector::BoWGDetector(void) 
    : enable_gui(false), frame_delay_ms(0), is_paused(false), db_wg(WG_WEIGHT_TYPE, WG_SCORING_TYPE, W_SCORING_TYPE) 
{
    voc = new BriefVocabulary(VOCABULARY_PATH);
    switch(W_WEIGHT_TYPE)
    {
        case DBoW2::TF_IDF:
            voc->setWeightingType(DBoW2::TF_IDF);
            break;
        case DBoW2::TF:
            voc->setWeightingType(DBoW2::TF);
            break;
        case DBoW2::IDF:
            voc->setWeightingType(DBoW2::IDF);
            break;
        case DBoW2::BINARY:
            voc->setWeightingType(DBoW2::BINARY);
            break;
    }
    
    switch(W_SCORING_TYPE)
    {
        case DBoW2::L1_NORM:
            voc->setScoringType(DBoW2::L1_NORM);
            break;
        case DBoW2::L2_NORM:
            voc->setScoringType(DBoW2::L2_NORM);
            break;
        case DBoW2::CHI_SQUARE:
            voc->setScoringType(DBoW2::CHI_SQUARE);
            break;
        case DBoW2::KL:
            voc->setScoringType(DBoW2::KL);
            break;
        case DBoW2::BHATTACHARYYA:
            voc->setScoringType(DBoW2::BHATTACHARYYA);
            break;
        case DBoW2::DOT_PRODUCT:
            voc->setScoringType(DBoW2::DOT_PRODUCT);
            break;
    }

    if (GEOM_DI)
        db.setVocabulary(*voc, true, DI_LEVEL);
    else
        db.setVocabulary(*voc, false, 0);

    db_wg.min_prev_score = MIN_PREV_W_SCORE;
    db_wg.min_prev_wg_score = MIN_PREV_WG_SCORE;
    db_wg.min_prev_dist_score = MIN_PREV_DIST_SCORE;
}

BoWGDetector::BoWGDetector(bool use_gui, int delay_ms) 
    : enable_gui(use_gui), frame_delay_ms(delay_ms), is_paused(false), db_wg(WG_WEIGHT_TYPE, WG_SCORING_TYPE, W_SCORING_TYPE) 
{
    voc = new BriefVocabulary(VOCABULARY_PATH);
    switch(W_WEIGHT_TYPE)
    {
        case DBoW2::TF_IDF:
            voc->setWeightingType(DBoW2::TF_IDF);
            break;
        case DBoW2::TF:
            voc->setWeightingType(DBoW2::TF);
            break;
        case DBoW2::IDF:
            voc->setWeightingType(DBoW2::IDF);
            break;
        case DBoW2::BINARY:
            voc->setWeightingType(DBoW2::BINARY);
            break;
    }
    
    switch(W_SCORING_TYPE)
    {
        case DBoW2::L1_NORM:
            voc->setScoringType(DBoW2::L1_NORM);
            break;
        case DBoW2::L2_NORM:
            voc->setScoringType(DBoW2::L2_NORM);
            break;
        case DBoW2::CHI_SQUARE:
            voc->setScoringType(DBoW2::CHI_SQUARE);
            break;
        case DBoW2::KL:
            voc->setScoringType(DBoW2::KL);
            break;
        case DBoW2::BHATTACHARYYA:
            voc->setScoringType(DBoW2::BHATTACHARYYA);
            break;
        case DBoW2::DOT_PRODUCT:
            voc->setScoringType(DBoW2::DOT_PRODUCT);
            break;
    }
    
    if (GEOM_DI)
        db.setVocabulary(*voc, true, DI_LEVEL);
    else
        db.setVocabulary(*voc, false, 0);

    db_wg.min_prev_score = MIN_PREV_W_SCORE;
    db_wg.min_prev_wg_score = MIN_PREV_WG_SCORE;
    db_wg.min_prev_dist_score = MIN_PREV_DIST_SCORE;

    if (enable_gui) {
        initializeGUI();
    }
}

BoWGDetector::~BoWGDetector(void)
{
}

void BoWGDetector::updateRowVector(std::vector<int>& row_vec, const std::vector<int>& indices)
{
    for (int idx : indices) {
        if (idx >= 0 && idx < static_cast<int>(row_vec.size())) {
            row_vec[idx] = 1;
        } else {
            std::cerr << "Index " << idx << " is out of bounds for row_vec of size " 
                      << row_vec.size() << std::endl;
        }
    }
}


void BoWGDetector::image_detect(cv::Mat image, bool is_query, int size, std::vector<int> &cor_row)
{
    if (enable_gui) {
        char key = cv::waitKey(1);
        if (key == 'p' || key == 'P') {
            togglePause();
        }
        waitIfPaused();
    }

    std::vector<cv::KeyPoint> keypoints;

    // center point
    cv::Point2f center_pt=cv::Point2f(image.cols/2,image.rows/2);

    // ItemID of the keyframe
    BoWG::ItemID kf_iid = db_wg.get_itemId();

    cv::Mat grayImage;
    cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);

    if (enable_gui) {
        char key = cv::waitKey(1);
        if (key == 'p' || key == 'P') {
            togglePause();
        }
        waitIfPaused();
    }

    std::vector<BRIEF::bitset> brief_descriptors;
    if (!MS_FEATURE) {
        // use fast
        cv::FAST(grayImage, keypoints, 10, true);
        cv::KeyPointsFilter::retainBest(keypoints, FEATURE_CNT);
        DVision::BriefExtractor extractor(BRIEF_PATTERN_FILE.c_str());
        extractor(grayImage, keypoints, brief_descriptors);
    }
    else {
        // use multi-scale fast
        std::vector<cv::Mat> gray_pyramid; 
        gray_pyramid.push_back(grayImage);
        for (int i = 0; i < MS_LEVELS - 1; i++) // use Gaussian Pyramid to detect multi-scale features
        {
            cv::Mat down_gray_image; // downsampled image
            cv::pyrDown(gray_pyramid.back(),down_gray_image);
            gray_pyramid.push_back(down_gray_image);
        }

        DVision::BriefExtractor extractor(BRIEF_PATTERN_FILE.c_str());
        for (int i = 0; i < MS_LEVELS; i++)
        {
            std::vector<cv::KeyPoint> tmp_keypts;
            cv::FAST(gray_pyramid[i], tmp_keypts, 10, true);
            cv::KeyPointsFilter::retainBest(tmp_keypts, FEATURE_CNT / std::pow(2, i));
            for (int j = 0; j < (int)tmp_keypts.size(); j++)
            {
                tmp_keypts[j].size = FEATURE_SIZE * pow(2,i);
                cv::KeyPoint key = tmp_keypts[j];
                key.pt.x = key.pt.x * pow(2,i); // scale the coordinates of points to the original image size
                key.pt.y = key.pt.y * pow(2,i);
                keypoints.push_back(key);
            }
            std::vector<BRIEF::bitset> tmp_descriptors;
            extractor(gray_pyramid[i], tmp_keypts, tmp_descriptors);
            brief_descriptors.insert(brief_descriptors.end(),tmp_descriptors.begin(),tmp_descriptors.end());
        }
    }

    if (enable_gui) {
        char key = cv::waitKey(1);
        if (key == 'p' || key == 'P') {
            togglePause();
        }
        waitIfPaused();
    }

    m_image_descriptors.push_back(brief_descriptors);
    m_image_keys.push_back(keypoints);
    map_kpts[kf_iid] = keypoints;
    map_des[kf_iid] = brief_descriptors;

    // obtain the bow vector of the current image
    DBoW2::BowVector cur_bow_vec;
    voc->transform(brief_descriptors, cur_bow_vec);

    std::cout << "word num: " << keypoints.size() << std::endl;

    std::vector<int> in_kernel_vec;
    if (USE_DISTRIBUTION) {
        // obtain the input of kernel density estimation
        in_kernel_vec = db_wg.kernel_input(keypoints,center_pt,DISTRIBUTION_BATCH);
    }

    // keyframe word groups
    std::vector<WordGroupID> kf_wgs;
    std::vector<cv::KeyPoint> wg_keypoints;
    if (USE_WG) {
        for (int i = 0; i < (int)keypoints.size(); i++)
        {
            cv::KeyPoint tmp_kp1 = keypoints[i];
            for (int j = i + 1; j < (int)keypoints.size(); j++)
            {
                cv::KeyPoint tmp_kp2 = keypoints[j];
                float distance = cv::norm(tmp_kp1.pt - tmp_kp2.pt);
                if (distance < tmp_kp1.size)
                {
                    //detect multi-scale feature and word pair
                    DBoW2::WordId wid1 = voc->transform(brief_descriptors[i]);
                    BoWG::WordGroupID wg_id = db_wg.queryWordGroup(wid1);
                    kf_wgs.push_back(wg_id);
                    wg_keypoints.push_back(tmp_kp1);
                }
                if (distance < tmp_kp2.size)
                {
                    DBoW2::WordId wid2 = voc->transform(brief_descriptors[j]);
                    BoWG::WordGroupID wg_id = db_wg.queryWordGroup(wid2);
                    kf_wgs.push_back(wg_id);
                    wg_keypoints.push_back(tmp_kp2);
                }
            }
        }

        std::cout << "word group num: " << kf_wgs.size() << std::endl; //total number of word groups in this image
        
        // sort kf_wgs for computing the BoWGVector of the keyframe
        std::sort(kf_wgs.begin(), kf_wgs.end());
    }

    m_image_wg_keys.push_back(wg_keypoints);
    BoWG::BoWGVector kf_bowgVector = db_wg.computeBoWGVector(kf_wgs);

    DBoW2::FeatureVector featvec;
    if (GEOM_DI) {
        voc->transform(brief_descriptors, cur_bow_vec, featvec, DI_LEVEL);
    }

    if (is_query)
    {
        if (enable_gui) {
            char key = cv::waitKey(1);
            if (key == 'p' || key == 'P') {
                togglePause();
            }
            waitIfPaused();
        }

        DBoW2::QueryResults in_ret;
        DBoW2::QueryResults ret;
        db.query(brief_descriptors, in_ret, size-DISLOCAL, size-DISLOCAL);

        if (USE_WG && USE_DISTRIBUTION) {
            db_wg.query_bowg(in_ret, ret, cur_bow_vec, kf_bowgVector, in_kernel_vec, size-DISLOCAL, size-DISLOCAL, 
                    W_WEIGHT, WG_WEIGHT, USE_TEMPORAL_SCORE, PREV_WEIGHT_TH, TEMPORAL_PARAM);
        }
        else if (USE_WG) {
            db_wg.query_bowg(in_ret, ret, cur_bow_vec, kf_bowgVector, size-DISLOCAL, size-DISLOCAL, 
                    W_WEIGHT, USE_TEMPORAL_SCORE, PREV_WEIGHT_TH, TEMPORAL_PARAM);
        }
        else {
            db_wg.query_words(in_ret, ret, cur_bow_vec, size-DISLOCAL, USE_TEMPORAL_SCORE, PREV_WEIGHT_TH, TEMPORAL_PARAM);
        }

        db_wg.res_table[kf_iid] = ret;

        if (GEOM_DI)
            db.add(cur_bow_vec, featvec);
        else
            db.add(brief_descriptors);
            

        db_wg.add(kf_bowgVector, kf_iid);

        db_wg.prev_bow_vec = cur_bow_vec;
        db_wg.prev_bowg_vec = kf_bowgVector;
        
        if (USE_DISTRIBUTION) {
            db_wg.dist_add(in_kernel_vec);
            db_wg.prev_dist_vec = in_kernel_vec;
        }

        // positive indices, to record the results
        std::vector<int> positive_indices;

        // consider match grouping
        // need to first sort ret in ascending ID
        std::vector<std::vector<int>> groupMatches;
        if (db_wg.matchGrouping(ret, groupMatches, SIMILARITY_TH, MAX_INTRAISLAND_GAP)) {
            // match a island with the highest island score
            int island_ID = db_wg.islandMatching(ret, groupMatches);
            std::vector<int> island = groupMatches[island_ID];

            // fundamental matrix solver
            DVision::FSolver m_fsolver;
            m_fsolver.setImageSize(image.cols, image.rows);

            // temporal consistency check, consider previous k islands 
            if (db_wg.temporalConsistency(ret, island, TEMPORAL_K, MAX_DISTANCE_BETWEEN_GROUPS, MAX_DISTANCE_BETWEEN_QUERIES)) {
                // find the frame that has the largest similarity score
                double max_sim_score = 0;
                BoWG::ItemID loop_ID; // this is the final loop closure candidate
                for (int i = 0; i < island.size(); i++) {
                    if (ret[island[i]].Score > max_sim_score)
                    {
                        loop_ID = ret[island[i]].Id;
                        max_sim_score = ret[island[i]].Score;
                    }
                }

                if (!USE_GEOM) {
                    // if no geometrical checking 
                    positive_indices.push_back(loop_ID);
                    updateRowVector(cor_row, positive_indices);
                }
                else {
                    // geometric check to finally determine the loop closure frame
                    // Exhaustive searching
                    if (GEOM_DI) {
                        // Direct table searching
                        DBoW2::EntryId best_entry_id = loop_ID;
                        if (isGeometricallyConsistent_DI<DVision::BRIEF::bitset, FBrief>(m_fsolver,db,m_image_descriptors,m_image_keys,best_entry_id,
                                keypoints,brief_descriptors,featvec,MIN_FPOINTS,MAX_REPROJECTION_ERROR,RANSAC_PROBABILITY,MAX_RANSAC_ITERATIONS,MAX_NEIGHBOR_RATIO)){
                            positive_indices.push_back(loop_ID);
                            updateRowVector(cor_row, positive_indices);
                        }
                    }
                    else {
                        std::vector<cv::DMatch> inlierMatches;
                        if (isGeometricallyConsistent_Exhaustive(map_des[kf_iid],map_kpts[kf_iid],map_des[loop_ID],map_kpts[loop_ID],inlierMatches,MIN_FPOINTS)){
                            positive_indices.push_back(loop_ID);
                            updateRowVector(cor_row, positive_indices);
                        }
                    }
                }
            }
        }
    }
    else
    {
        if (GEOM_DI)
            db.add(cur_bow_vec, featvec);
        else
            db.add(brief_descriptors);
        
        db_wg.add(kf_bowgVector, kf_iid);

        db_wg.prev_bow_vec = cur_bow_vec;
        db_wg.prev_bowg_vec = kf_bowgVector;
        
        if (USE_DISTRIBUTION) {
            db_wg.dist_add(in_kernel_vec);
            db_wg.prev_dist_vec = in_kernel_vec;
        }
    }
}

void BoWGDetector::saveResults(const std::string& filename, const std::vector<std::vector<int>>& res_matrix) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return;
    }

    for (size_t i = 0; i < res_matrix.size(); ++i) {
        bool has_loop = false;
        std::vector<int> loop_frames;

        for (size_t j = 0; j < res_matrix[i].size(); ++j) {
            if (res_matrix[i][j] == 1) {
                has_loop = true;
                loop_frames.push_back(j + 1);
            }
        }

        if (has_loop) {
            file << (i + 1) << ": ";
            for (size_t j = 0; j < loop_frames.size(); ++j) {
                file << loop_frames[j];
                if (j < loop_frames.size() - 1) {
                    file << ",";
                }
            }
            file << "\n";
        }
    }

    file.close();
    std::cout << "Parsed loop closure result saved to " << filename << std::endl;
    std::cout << "---------------------------------------" << std::endl;
}

void BoWGDetector::initializeGUI()
{
    cv::namedWindow(main_window, cv::WINDOW_NORMAL);
    cv::resizeWindow(main_window, display_width, display_height);
    display_image = cv::Mat(display_height, display_width, CV_8UC3, cv::Scalar(0, 0, 0));
}

void BoWGDetector::drawFeatures(cv::Mat& image, const std::vector<cv::KeyPoint>& keypoints, const std::vector<cv::KeyPoint>& wg_keypoints)
{
    cv::Mat overlay = image.clone();
    for (const auto& kp : keypoints) {
        cv::circle(image, kp.pt, kp.size, cv::Scalar(0, 255, 0), 1);
    }
    for (const auto& kp : wg_keypoints) {
        cv::circle(overlay, kp.pt, kp.size, cv::Scalar(255, 0, 0), -1);
        cv::circle(image, kp.pt, kp.size, cv::Scalar(255, 0, 0), 1);
    }

    double alpha = 0.3;
    cv::addWeighted(overlay, alpha, image, 1 - alpha, 0, image);
}

void BoWGDetector::waitIfPaused()
{
    if (!is_paused) {
        if (frame_delay_ms > 0) {
            int steps = frame_delay_ms / 10;
            for (int i = 0; i < steps && !is_paused; i++) {
                char key = cv::waitKey(10);
                if (key == 'p' || key == 'P') {
                    togglePause();
                    break;
                }
            }
            if (!is_paused && frame_delay_ms % 10 > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(frame_delay_ms % 10));
            }
        }
        return;
    }

    while (is_paused) {
        char key = cv::waitKey(50);
        if (key == 'p' || key == 'P') {
            is_paused = false;
            if (enable_gui) {
                cv::putText(display_image, "Resuming...", 
                           cv::Point(padding, display_height - padding), 
                           cv::FONT_HERSHEY_SIMPLEX, 0.7, 
                           cv::Scalar(0, 255, 0), 2);
                cv::imshow(main_window, display_image);
                cv::waitKey(1);
            }
            break;
        }
    }
}

void BoWGDetector::updateGUI(const cv::Mat& current_frame, 
                            const std::vector<cv::KeyPoint>& keypoints,
                            const std::vector<cv::KeyPoint>& wg_keypoints,
                            const cv::Mat& loop_frame, 
                            const std::vector<cv::KeyPoint>& loop_keypoints,
                            const std::vector<cv::KeyPoint>& loop_wg_keypoints,
                            int loop_frame_id)
{
    display_image = cv::Mat(display_height, display_width, CV_8UC3, cv::Scalar(240, 240, 240));

    int frame_width = (display_width - 3*padding) / 2;
    int frame_height = display_height - 2*padding - title_height;
    
    cv::rectangle(display_image, 
                 cv::Point(padding, padding + title_height), 
                 cv::Point(padding + frame_width, padding + title_height + frame_height), 
                 cv::Scalar(100, 100, 100), border);
    cv::rectangle(display_image, 
                 cv::Point(2*padding + frame_width, padding + title_height), 
                 cv::Point(2*padding + 2*frame_width, padding + title_height + frame_height), 
                 cv::Scalar(100, 100, 100), border);

    cv::Mat current_display;
    if(!current_frame.empty()) {
        current_display = current_frame.clone();
        drawFeatures(current_display, keypoints, wg_keypoints);
        
        double aspect_ratio = static_cast<double>(current_frame.cols) / current_frame.rows;
        int target_width = frame_width - 2*border;
        int target_height = frame_height - 2*border;
        
        if(static_cast<double>(target_width) / target_height > aspect_ratio) {
            target_width = static_cast<int>(target_height * aspect_ratio);
        } else {
            target_height = static_cast<int>(target_width / aspect_ratio);
        }

        cv::Mat resized_current;
        cv::resize(current_display, resized_current, cv::Size(target_width, target_height));

        int x_offset = padding + border + (frame_width - 2*border - target_width) / 2;
        int y_offset = padding + title_height + border + (frame_height - 2*border - target_height) / 2;

        cv::Mat roi = display_image(cv::Rect(x_offset, y_offset, target_width, target_height));
        resized_current.copyTo(roi);
    }

    std::string current_title = "Current Frame (ID: " + std::to_string(db_wg.cur_image_id) + ")";
    cv::putText(display_image, current_title,
                cv::Point(padding, padding + title_height/2), 
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2);

    if (!loop_frame.empty()) {
        cv::Mat loop_display = loop_frame.clone();
        drawFeatures(loop_display, loop_keypoints, loop_wg_keypoints);
        
        double aspect_ratio = static_cast<double>(loop_frame.cols) / loop_frame.rows;
        int target_width = frame_width - 2*border;
        int target_height = frame_height - 2*border;
        
        if(static_cast<double>(target_width) / target_height > aspect_ratio) {
            target_width = static_cast<int>(target_height * aspect_ratio);
        } else {
            target_height = static_cast<int>(target_width / aspect_ratio);
        }

        cv::Mat resized_loop;
        cv::resize(loop_display, resized_loop, cv::Size(target_width, target_height));

        int x_offset = 2*padding + frame_width + border + (frame_width - 2*border - target_width) / 2;
        int y_offset = padding + title_height + border + (frame_height - 2*border - target_height) / 2;

        cv::Mat roi = display_image(cv::Rect(x_offset, y_offset, target_width, target_height));
        resized_loop.copyTo(roi);

        std::string loop_title = "Loop Frame (ID: " + std::to_string(loop_frame_id) + ")";
        cv::putText(display_image, loop_title,
                    cv::Point(2*padding + frame_width, padding + title_height/2), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2);
    } else {
        cv::putText(display_image, "No Loop Detected",
                    cv::Point(2*padding + frame_width, padding + title_height/2), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2);
    }

    cv::imshow(main_window, display_image);
    char key = cv::waitKey(1);
    if (key == 'p' || key == 'P') {
        togglePause();
    }
    waitIfPaused();
}

} // namespace BoWGDetector