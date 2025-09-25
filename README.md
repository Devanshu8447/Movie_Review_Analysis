# Movie Review Analysis

## Overview
This project performs sentiment analysis on movie reviews using Long Short Term Memory(LSTM). It predicts whether a movie review is positive or negative based on the text input by users.

## Features
- Interactive web UI built with Streamlit.
- Movie review text input for sentiment prediction.
- Uses a pretrained TensorFlow/Keras model for classification.

## Setup and Installation

1. Clone the repository:  
  git clone https://github.com/Devanshu8447/Movie_Review_Analysis.git
  cd Movie_Review_Analysis


2. Create and activate a Python virtual environment:  
- On Windows:  
  ```
  python -m venv myenv
  myenv\Scripts\activate
  ```
- On macOS/Linux:  
  ```
  python3 -m venv myenv
  source myenv/bin/activate
  ```

3. Install dependencies:  
   pip install -r requirements.txt

## Running the Application

Start the Streamlit app:
streamlit run app.py

Open the provided local URL in your browser to use the app.

## Project Structure

- `app.py`: Streamlit app with user interface and prediction logic.
- `model.pk1`: Pretrained sentiment analysis model.
- `requirements.txt`: Python dependencies for the project.

