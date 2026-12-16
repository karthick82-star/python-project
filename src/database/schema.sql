-- MySQL Relational Schema for Olist E-Commerce Fulfilment & Delivery Performance Analysis

CREATE DATABASE IF NOT EXISTS olist_analytics
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE olist_analytics;

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    customer_unique_id VARCHAR(64) NOT NULL,
    customer_zip_code_prefix VARCHAR(10) NOT NULL,
    customer_city VARCHAR(120) NOT NULL,
    customer_state CHAR(4) NOT NULL,
    INDEX idx_customers_state (customer_state),
    INDEX idx_customers_zip (customer_zip_code_prefix)
);

CREATE TABLE IF NOT EXISTS sellers (
    seller_id VARCHAR(64) PRIMARY KEY,
    seller_zip_code_prefix VARCHAR(10) NOT NULL,
    seller_city VARCHAR(120) NOT NULL,
    seller_state CHAR(4) NOT NULL,
    INDEX idx_sellers_state (seller_state),
    INDEX idx_sellers_zip (seller_zip_code_prefix)
);

CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR(64) PRIMARY KEY,
    product_category_name VARCHAR(120) NOT NULL,
    product_name_length DOUBLE,
    product_description_length DOUBLE,
    product_photos_qty DOUBLE,
    product_weight_g DOUBLE,
    product_length_cm DOUBLE,
    product_height_cm DOUBLE,
    product_width_cm DOUBLE,
    INDEX idx_products_category (product_category_name)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL,
    order_status VARCHAR(32) NOT NULL,
    order_purchase_timestamp DATETIME NOT NULL,
    order_approved_at DATETIME NULL,
    order_delivered_carrier_date DATETIME NULL,
    order_delivered_customer_date DATETIME NULL,
    order_estimated_delivery_date DATETIME NOT NULL,
    CONSTRAINT fk_orders_customer FOREIGN KEY (customer_id)
        REFERENCES customers(customer_id)
        ON DELETE CASCADE,
    INDEX idx_orders_status (order_status),
    INDEX idx_orders_purchase_ts (order_purchase_timestamp)
);

CREATE TABLE IF NOT EXISTS order_items (
    order_id VARCHAR(64) NOT NULL,
    order_item_id INT NOT NULL,
    product_id VARCHAR(64) NOT NULL,
    seller_id VARCHAR(64) NOT NULL,
    shipping_limit_date DATETIME NULL,
    price DECIMAL(12, 2) NOT NULL DEFAULT 0.00,
    freight_value DECIMAL(12, 2) NOT NULL DEFAULT 0.00,
    PRIMARY KEY (order_id, order_item_id),
    CONSTRAINT fk_items_order FOREIGN KEY (order_id)
        REFERENCES orders(order_id)
        ON DELETE CASCADE,
    CONSTRAINT fk_items_product FOREIGN KEY (product_id)
        REFERENCES products(product_id),
    CONSTRAINT fk_items_seller FOREIGN KEY (seller_id)
        REFERENCES sellers(seller_id),
    INDEX idx_items_seller (seller_id),
    INDEX idx_items_product (product_id)
);

CREATE TABLE IF NOT EXISTS payments (
    order_id VARCHAR(64) NOT NULL,
    payment_sequential INT NOT NULL,
    payment_type VARCHAR(40) NOT NULL,
    payment_installments INT NOT NULL DEFAULT 1,
    payment_value DECIMAL(12, 2) NOT NULL DEFAULT 0.00,
    PRIMARY KEY (order_id, payment_sequential),
    CONSTRAINT fk_payments_order FOREIGN KEY (order_id)
        REFERENCES orders(order_id)
        ON DELETE CASCADE,
    INDEX idx_payments_type (payment_type)
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id VARCHAR(64) NOT NULL,
    order_id VARCHAR(64) NOT NULL,
    review_score TINYINT NOT NULL,
    review_comment_title TEXT NULL,
    review_comment_message TEXT NULL,
    review_creation_date DATETIME NULL,
    review_answer_timestamp DATETIME NULL,
    PRIMARY KEY (review_id, order_id),
    CONSTRAINT fk_reviews_order FOREIGN KEY (order_id)
        REFERENCES orders(order_id)
        ON DELETE CASCADE,
    INDEX idx_reviews_score (review_score)
);
