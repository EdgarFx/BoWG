/**
 * File: BriefExtractor.h
 * Date: Dec 2024
 * Author: Xiang Fei
 * Description: the extractor of brief descriptors
 * Cite: VINS-Mono
 *
 */

#ifndef __D_BRIEF_EXTRACTOR__
#define __D_BRIEF_EXTRACTOR__

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc/types_c.h>
#include <vector>
#include <boost/dynamic_bitset.hpp>

namespace DVision {
/**
 * @brief For computing BRIEF descriptors of keypoints using
 * predefined BRIEF patterns
 */
class BriefExtractor
{
public:
	/**
	 * @brief Compute the BRIEF descriptors of the given keypoints in an image
	 *
	 * @param im Input
	 * @param keys Input
	 * @param descriptors Output
	 */
	virtual void operator()(const cv::Mat &im, std::vector<cv::KeyPoint> &keys, std::vector<BRIEF::bitset> &descriptors) const;

	/**
	 * @brief Load the pattern that was used to build the BRIEF vocabulary,
	 * to make the descriptors compatible with the predefined vocabulary.
	 *
	 * This is because DVision::BRIEF computes a random pattern by default
	 * when the object is created.
	 *
	 * @param pattern_file BRIEF pattern file
	 */
	BriefExtractor(const std::string &pattern_file);

	// BRIEF descriptor
	DVision::BRIEF m_brief;
};

} // namespace DVision

#endif